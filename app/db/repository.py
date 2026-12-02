"""
All database read/write operations for the siglip service.
Uses the async connection pool. All identifiers are double-quoted.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger("siglip.db.repository")

# ── Text search SQL ───────────────────────────────────────────────────────────
# Same scoring as WoSemanticSearch/app/search.py, but the vectors come from the
# per-model store "ServiceTextEmbedding" for the model TEI currently serves, so
# any embedding model/dimension works. WoService.titleEmb/descEmb are not used.
_RANKING_BASE = """
    SELECT s.id, s.title, s.description,
           1 - (e."titleEmb" <=> %(q)s::vector) AS title_sim,
           1 - (e."descEmb"  <=> %(q)s::vector) AS desc_sim,
           %(w)s * (1 - (e."descEmb"  <=> %(q)s::vector))
             + (1 - %(w)s) * (1 - (e."titleEmb" <=> %(q)s::vector)) AS score
    FROM "WoService" s
    JOIN "ServiceTextEmbedding" e ON e."serviceId" = s.id AND e."textModel" = %(m)s
    WHERE s."isActive"
    ORDER BY score DESC
"""
RANKING_SQL = _RANKING_BASE + "    LIMIT %(top_n)s;\n"
RANKING_ALL_SQL = _RANKING_BASE + ";\n"


async def text_search(
    pool: AsyncConnectionPool,
    query_vector: list[float],
    desc_weight: float,
    top_n: int,
    return_all: bool = False,
    *,
    text_model: str,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Cosine similarity search against the per-model title/desc embeddings of `text_model`."""
    vec_str = "[" + ",".join(str(v) for v in query_vector) + "]"
    sql = RANKING_ALL_SQL if return_all else RANKING_SQL
    params: dict[str, Any] = {"q": vec_str, "w": desc_weight, "m": text_model}
    if not return_all:
        params["top_n"] = top_n

    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        rows = await cur.fetchall()

    items = [
        {
            "service": r[1],
            "service_id": r[0],
            "description": r[2],
            "rank": idx,
            "score": round(float(r[5]), 4),
            "title_sim": float(r[3]),
            "desc_sim": float(r[4]),
        }
        for idx, r in enumerate(rows, start=1)
    ]
    if return_all:
        return items[:top_n], items
    return items


async def get_all_service_profiles(
    pool: AsyncConnectionPool,
    image_model: str,
) -> dict[int, dict[str, Any]]:
    """
    Load ServiceImageProfile rows into memory at startup / after catalog upsert.
    Returns {service_id: profile_dict} matching photoToWorkOrder's load_cached_service_profiles.
    """
    import numpy as np
    import torch

    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT s.id, s.title, s.description,
                   p."visualLine", p."textUsed", p."textEmb"
            FROM "ServiceImageProfile" p
            JOIN "WoService" s ON p."serviceId" = s.id
            WHERE p."imageModel" = %s AND s."isActive"
            ORDER BY s.id;
            """,
            (image_model,),
        )
        rows = await cur.fetchall()

    profiles: dict[int, dict[str, Any]] = {}
    for r in rows:
        svc_id, title, desc, visual_line, text_used, text_emb = r
        tensor_vec = None
        if text_emb is not None and visual_line and visual_line.strip():
            if hasattr(text_emb, "to_numpy"):
                arr = text_emb.to_numpy().astype(np.float32)
            elif hasattr(text_emb, "to_list"):
                arr = np.asarray(text_emb.to_list(), dtype=np.float32)
            elif hasattr(text_emb, "tolist"):
                arr = np.asarray(text_emb.tolist(), dtype=np.float32)
            elif isinstance(text_emb, str):
                clean = text_emb.strip("[]")
                arr = np.fromstring(clean, sep=",", dtype=np.float32)
            else:
                arr = np.asarray(text_emb, dtype=np.float32)
            tensor_vec = torch.from_numpy(arr)
            norm = torch.norm(tensor_vec, p=2)
            if norm > 0:
                tensor_vec = tensor_vec / norm

        profiles[svc_id] = {
            "id": svc_id,
            "title": title,
            "description": desc or "",
            "visual_line": visual_line if (visual_line and visual_line.strip()) else None,
            "text_used": text_used,
            "vector": tensor_vec,
        }
    return profiles


async def insert_decision_log(
    pool: AsyncConnectionPool,
    data: dict[str, Any],
) -> int:
    """
    Insert a row into DecisionLog inside a transaction.
    If data contains 'idempotency_key', acquires pg_advisory_xact_lock first
    to prevent concurrent duplicate inserts with the same key.
    Returns the new row id.
    """
    idem_key = data.get("idempotency_key")

    async with pool.connection() as conn:
        async with conn.transaction():
            if idem_key:
                # Serialise concurrent requests with same key
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s));",
                    (str(idem_key),),
                )
                # Double-check: another request may have inserted while we waited
                existing = await _find_by_idempotency_key_in_txn(conn, str(idem_key))
                if existing is not None:
                    return existing["id"]

            models_val = {
                "text": data.get("text_model", ""),
                "image": data.get("image_model", ""),
                "reranker": data.get("reranker_model", ""),
            }
            if idem_key:
                models_val["idempotency_key"] = idem_key
            if data.get("text_guard"):
                models_val["text_guard"] = data["text_guard"]
            if data.get("agree_mode"):
                models_val["agree_mode"] = data["agree_mode"]
            if data.get("intent"):
                models_val["intent"] = {k: data["intent"][k] for k in ("label", "prob", "acted")}
            if data.get("llm"):
                models_val["llm"] = {k: data["llm"].get(k) for k in (
                    "model", "served_model", "trigger", "intent", "service", "confidence", "photo_matches", "promoted",
                    "input_tokens", "output_tokens", "cost_usd", "latency_ms", "error")}
            if data.get("source"):
                models_val["source"] = data["source"]

            cur = await conn.execute(
                """
                INSERT INTO "DecisionLog" (
                    description, "photoRef", "photoHash", location,
                    "textTop", "imageTop", pool, "rerankScores",
                    "topServiceId", confidence, gap, agree,
                    action, "wouldBeAction", reason, models,
                    "configVersion", timings
                ) VALUES (
                    %(description)s, %(photo_ref)s, %(photo_hash)s, %(location)s,
                    %(text_top)s, %(image_top)s, %(pool)s, %(rerank_scores)s,
                    %(top_service_id)s, %(confidence)s, %(gap)s, %(agree)s,
                    %(action)s, %(would_be_action)s, %(reason)s, %(models)s,
                    %(config_version)s, %(timings)s
                ) RETURNING id;
                """,
                {
                    "description": data.get("description") if data.get("store_description", True) else None,
                    "photo_ref": data.get("photo_ref"),
                    "photo_hash": data.get("photo_hash"),
                    "location": data.get("location"),
                    "text_top": json.dumps(data["text_top"]) if data.get("text_top") else None,
                    "image_top": json.dumps(data["image_top"]) if data.get("image_top") else None,
                    "pool": json.dumps(data["pool"]) if data.get("pool") else None,
                    "rerank_scores": json.dumps(data["rerank_scores"]) if data.get("rerank_scores") else None,
                    "top_service_id": data.get("top_service_id"),
                    "confidence": data.get("confidence"),
                    "gap": data.get("gap"),
                    "agree": data.get("agree"),
                    "action": data["action"],
                    "would_be_action": data["would_be_action"],
                    "reason": data.get("reason"),
                    "models": json.dumps(models_val),
                    "config_version": data.get("config_version", ""),
                    "timings": json.dumps(data.get("timings", {})),
                },
            )
            row = await cur.fetchone()
            return row[0]


async def _find_by_idempotency_key_in_txn(
    conn, key: str
) -> dict[str, Any] | None:
    """Used inside a transaction to check for duplicate idempotency keys."""
    cur = await conn.execute(
        "SELECT id FROM \"DecisionLog\" WHERE models->>'idempotency_key' = %s ORDER BY id DESC LIMIT 1;",
        (key,),
    )
    row = await cur.fetchone()
    if row:
        return {"id": row[0]}
    return None


async def get_decision_log_by_idempotency_key(
    pool: AsyncConnectionPool, key: str
) -> dict[str, Any] | None:
    """Check if a decision with this idempotency key already exists (before lock)."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT id, "createdAt", description, action, "wouldBeAction",
                   "topServiceId", confidence, gap, agree, reason,
                   "textTop", "imageTop", pool, "rerankScores",
                   "configVersion", timings, models
            FROM "DecisionLog"
            WHERE models->>'idempotency_key' = %s
            ORDER BY id DESC LIMIT 1;
            """,
            (key,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "created_at": row[1],
            "description": row[2],
            "action": row[3],
            "would_be_action": row[4],
            "top_service_id": row[5],
            "confidence": row[6],
            "gap": row[7],
            "agree": row[8],
            "reason": row[9],
            "text_top": row[10],
            "image_top": row[11],
            "pool": row[12],
            "rerank_scores": row[13],
            "config_version": row[14],
            "timings": row[15],
            "models": row[16],
        }


async def get_decision_log(
    pool: AsyncConnectionPool, decision_id: int
) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT id, "createdAt", description, action, "wouldBeAction",
                   "topServiceId", confidence, gap, agree, reason,
                   pool, models
            FROM "DecisionLog" WHERE id = %s;
            """,
            (decision_id,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "created_at": row[1],
            "action": row[3],
            "would_be_action": row[4],
            "confidence": row[6],
            "pool": row[10],
        }


async def get_decision_detail(pool: AsyncConnectionPool, decision_id: int) -> dict[str, Any] | None:
    """Everything the operator UI shows for one decision."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT d.id, d."createdAt", d.description, d.location, d."photoRef", d.action, d."wouldBeAction",
                   d.reason, d.confidence, d.gap, d.agree, s.title, d."textTop", d."imageTop",
                   d."rerankScores", d.models, d.timings, d."configVersion"
            FROM "DecisionLog" d LEFT JOIN "WoService" s ON s.id = d."topServiceId"
            WHERE d.id = %s;
            """,
            (decision_id,),
        )
        r = await cur.fetchone()
    if not r:
        return None

    def j(v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return None
        return v

    def slim(items, keys):
        return [{k: it.get(k) for k in keys if k in it} for it in (j(items) or [])][:10]

    models = j(r[15]) or {}
    return {
        "id": r[0], "created_at": r[1].isoformat() if r[1] else None, "description": r[2], "location": r[3],
        "photo_url": f"/v1/decisions/{r[0]}/photo" if r[4] else None,
        "action": r[5], "would_be_action": r[6], "reason": r[7], "confidence": r[8], "gap": r[9], "agree": r[10],
        "top_service_title": r[11],
        "text_top": slim(r[12], ("service", "score", "rank")),
        "image_top": slim(r[13], ("service", "score", "rank")),
        "candidates": slim(r[14], ("service", "confidence", "text_score", "text_rank", "image_rank")),
        "source": models.get("source"), "intent": models.get("intent"), "llm": models.get("llm"),
        "text_guard": models.get("text_guard"), "agree_mode": models.get("agree_mode"),
        "models": {k: models.get(k) for k in ("text", "image", "reranker")},
        "timings": j(r[16]) or {}, "config_version": r[17],
    }


async def get_decision_photo_ref(pool: AsyncConnectionPool, decision_id: int) -> str | None:
    async with pool.connection() as conn:
        cur = await conn.execute('SELECT "photoRef" FROM "DecisionLog" WHERE id = %s;', (decision_id,))
        r = await cur.fetchone()
    return r[0] if r else None


async def update_decision_feedback(
    pool: AsyncConnectionPool,
    decision_id: int,
    service_id: int,
) -> dict[str, Any]:
    async with pool.connection() as conn:
        # Verify decision exists
        cur = await conn.execute(
            'SELECT pool FROM "DecisionLog" WHERE id = %s;', (decision_id,)
        )
        row = await cur.fetchone()
        if not row:
            raise ValueError(f"Decision {decision_id} not found")

        pool_data = row[0]
        if isinstance(pool_data, str):
            pool_list = json.loads(pool_data)
        elif isinstance(pool_data, list):
            pool_list = pool_data
        else:
            pool_list = []

        # Verify service exists
        cur2 = await conn.execute(
            'SELECT 1 FROM "WoService" WHERE id = %s;', (service_id,)
        )
        if not await cur2.fetchone():
            raise ValueError(f"Service {service_id} not found")

        pool_contains_final = any(
            item.get("service_id") == service_id for item in pool_list
        )

        cur3 = await conn.execute(
            """
            UPDATE "DecisionLog"
            SET "finalServiceId" = %s,
                "finalAt" = now(),
                "poolContainsFinal" = %s
            WHERE id = %s
            RETURNING id, "finalServiceId", "finalAt", "poolContainsFinal";
            """,
            (service_id, pool_contains_final, decision_id),
        )
        updated = await cur3.fetchone()
        await conn.commit()

    return {
        "status": "ok",
        "decision_id": updated[0],
        "final_service_id": updated[1],
        "final_at": updated[2].isoformat() if updated[2] else None,
        "pool_contains_final": updated[3],
    }


async def get_all_services(
    pool: AsyncConnectionPool,
    include_inactive: bool = False,
) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        if include_inactive:
            cur = await conn.execute(
                'SELECT id, title, description, keywords, "isActive", "embeddingModel", "updatedAt" '
                'FROM "WoService" ORDER BY title ASC;'
            )
        else:
            cur = await conn.execute(
                'SELECT id, title, description, keywords, "isActive", "embeddingModel", "updatedAt" '
                'FROM "WoService" WHERE "isActive" ORDER BY title ASC;'
            )
        rows = await cur.fetchall()

    results = []
    for r in rows:
        results.append({
            "id": r[0],
            "title": r[1],
            "description": r[2],
            "keywords": r[3],
            "is_active": r[4],
            "embedding_model": r[5],
            "updated_at": r[6].isoformat() if r[6] else None,
        })
    return results


async def _upsert_text_embedding(
    conn,
    service_id: int,
    text_model: str,
    title_vec: str,
    desc_vec: str,
    dim: int,
    content_hash: str,
) -> None:
    await conn.execute(
        """
        INSERT INTO "ServiceTextEmbedding"
            ("serviceId", "textModel", "dim", "titleEmb", "descEmb", "contentHash", "updatedAt")
        VALUES (%s, %s, %s, %s::vector, %s::vector, %s, now())
        ON CONFLICT ("serviceId", "textModel") DO UPDATE SET
            "dim" = EXCLUDED."dim",
            "titleEmb" = EXCLUDED."titleEmb",
            "descEmb" = EXCLUDED."descEmb",
            "contentHash" = EXCLUDED."contentHash",
            "updatedAt" = now();
        """,
        (service_id, text_model, dim, title_vec, desc_vec, content_hash),
    )


def _legacy_note(write_legacy: bool, service_id: int, text_model: str) -> None:
    if not write_legacy:
        logger.warning(
            'Service %s embedded with %s only in "ServiceTextEmbedding"; the original '
            '"WoService"."titleEmb"/"descEmb" (English model) were left unchanged and must be '
            "re-embedded by the English stack if the title/description changed.",
            service_id, text_model,
        )


async def upsert_service(
    pool: AsyncConnectionPool,
    title: str,
    description: str,
    keywords: str | None,
    is_active: bool,
    title_emb: list[float],
    desc_emb: list[float],
    embedding_model: str,
    existing_id: int | None = None,
    *,
    text_dim: int,
    content_hash: str,
    write_legacy: bool,
) -> dict[str, Any]:
    """
    Upsert a service and its text embeddings in one transaction. Vectors always go to
    "ServiceTextEmbedding" for `embedding_model`; the original WoService vector columns
    are written only when write_legacy (TEI serves the legacy English model).
    """
    title_vec = "[" + ",".join(str(v) for v in title_emb) + "]"
    desc_vec = "[" + ",".join(str(v) for v in desc_emb) + "]"
    legacy_t = title_vec if write_legacy else None
    legacy_d = desc_vec if write_legacy else None
    legacy_m = embedding_model if write_legacy else None

    async with pool.connection() as conn:
        async with conn.transaction():
            if existing_id is not None:
                cur = await conn.execute(
                    """
                    UPDATE "WoService"
                    SET title = %s, description = %s, keywords = %s,
                        "isActive" = %s,
                        "embeddingModel" = COALESCE(%s, "embeddingModel"),
                        "titleEmb" = COALESCE(%s::vector, "titleEmb"),
                        "descEmb" = COALESCE(%s::vector, "descEmb"),
                        "updatedAt" = now()
                    WHERE id = %s
                    RETURNING id, title, "updatedAt";
                    """,
                    (title, description, keywords, is_active,
                     legacy_m, legacy_t, legacy_d, existing_id),
                )
            else:
                cur = await conn.execute(
                    """
                    INSERT INTO "WoService"
                        (title, description, keywords, "isActive",
                         "embeddingModel", "titleEmb", "descEmb", "updatedAt")
                    VALUES (%s, %s, %s, %s, %s, %s::vector, %s::vector, now())
                    ON CONFLICT (title) DO UPDATE
                        SET description = EXCLUDED.description,
                            keywords = EXCLUDED.keywords,
                            "isActive" = EXCLUDED."isActive",
                            "embeddingModel" = COALESCE(EXCLUDED."embeddingModel", "WoService"."embeddingModel"),
                            "titleEmb" = COALESCE(EXCLUDED."titleEmb", "WoService"."titleEmb"),
                            "descEmb" = COALESCE(EXCLUDED."descEmb", "WoService"."descEmb"),
                            "updatedAt" = now()
                    RETURNING id, title, "updatedAt";
                    """,
                    (title, description, keywords, is_active,
                     legacy_m, legacy_t, legacy_d),
                )
            row = await cur.fetchone()
            await _upsert_text_embedding(conn, row[0], embedding_model, title_vec, desc_vec, text_dim, content_hash)
    _legacy_note(write_legacy, row[0], embedding_model)
    return {"id": row[0], "title": row[1], "updated_at": row[2].isoformat() if row[2] else None}


async def upsert_service_image_profile(
    pool: AsyncConnectionPool,
    service_id: int,
    image_model: str,
    visual_line: str | None,
    text_used: str,
    text_emb: list[float],
    truncated: bool,
) -> None:
    emb_vec = "[" + ",".join(str(v) for v in text_emb) + "]"
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO "ServiceImageProfile"
                ("serviceId", "imageModel", "visualLine", "textUsed",
                 "truncated", "textEmb", "updatedAt")
            VALUES (%s, %s, %s, %s, %s, %s::vector, now())
            ON CONFLICT ("serviceId", "imageModel") DO UPDATE SET
                "visualLine" = EXCLUDED."visualLine",
                "textUsed" = EXCLUDED."textUsed",
                "truncated" = EXCLUDED."truncated",
                "textEmb" = EXCLUDED."textEmb",
                "updatedAt" = now();
            """,
            (service_id, image_model, visual_line, text_used, truncated, emb_vec),
        )
        await conn.commit()


async def soft_delete_service(pool: AsyncConnectionPool, service_id: int) -> bool:
    """Soft-delete by setting isActive=false. Returns True if row found."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            'UPDATE "WoService" SET "isActive" = FALSE, "updatedAt" = now() WHERE id = %s RETURNING id;',
            (service_id,),
        )
        row = await cur.fetchone()
        await conn.commit()
    return row is not None


async def get_service_by_id(
    pool: AsyncConnectionPool, service_id: int
) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cur = await conn.execute(
            'SELECT id, title, description, keywords, "isActive", "embeddingModel", "updatedAt" '
            'FROM "WoService" WHERE id = %s;',
            (service_id,),
        )
        row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0], "title": row[1], "description": row[2],
        "keywords": row[3], "is_active": row[4],
        "embedding_model": row[5],
        "updated_at": row[6].isoformat() if row[6] else None,
    }


async def get_service_by_title(
    pool: AsyncConnectionPool, title: str
) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cur = await conn.execute(
            'SELECT id, title, description, keywords, "isActive", "embeddingModel" '
            'FROM "WoService" WHERE title = %s;',
            (title,),
        )
        row = await cur.fetchone()
    if not row:
        return None
    return {"id": row[0], "title": row[1], "description": row[2],
            "keywords": row[3], "is_active": row[4], "embedding_model": row[5]}


async def get_recent_decisions(
    pool: AsyncConnectionPool, limit: int = 20, actions: list[str] | None = None
) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT d.id, d."createdAt", d.description, d.action, d."wouldBeAction",
                   d."topServiceId", s_top.title, d.confidence,
                   d."finalServiceId", s_final.title, d.timings, d.models, d.reason, d.location, d."photoRef"
            FROM "DecisionLog" d
            LEFT JOIN "WoService" s_top ON d."topServiceId" = s_top.id
            LEFT JOIN "WoService" s_final ON d."finalServiceId" = s_final.id
            WHERE (%s::text[] IS NULL OR d.action = ANY(%s::text[]))
            ORDER BY d.id DESC LIMIT %s;
            """,
            (actions, actions, limit),
        )
        rows = await cur.fetchall()

    results = []
    for row in rows:
        timings_data = row[10]
        models = row[11]
        if isinstance(models, str):
            try:
                models = json.loads(models)
            except Exception:
                models = {}
        latency_ms = None
        if timings_data:
            if isinstance(timings_data, str):
                timings_data = json.loads(timings_data)
            if isinstance(timings_data, dict):
                latency_ms = timings_data.get("total_ms")
        results.append({
            "id": row[0],
            "created_at": row[1].isoformat() if row[1] else None,
            "description": row[2],
            "action": row[3],
            "would_be_action": row[4],
            "top_service_id": row[5],
            "top_service_title": row[6],
            "confidence": row[7],
            "final_service_id": row[8],
            "final_service_title": row[9],
            "latency_ms": latency_ms,
            "source": (models or {}).get("source"),
            "llm": (models or {}).get("llm"),
            "intent": (models or {}).get("intent"),
            "reason": row[12],
            "location": row[13],
            "photo_url": f"/v1/decisions/{row[0]}/photo" if row[14] else None,
        })
    return results


async def get_service_by_title_ci(
    pool: AsyncConnectionPool, title: str
) -> dict[str, Any] | None:
    """Case-insensitive trimmed title lookup."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT id, title, description, keywords, "isActive", "embeddingModel"
            FROM "WoService"
            WHERE lower(trim(title)) = lower(trim(%s));
            """,
            (title,),
        )
        row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "title": row[1],
        "description": row[2],
        "keywords": row[3],
        "is_active": row[4],
        "embedding_model": row[5],
    }


async def get_service_by_id(
    pool: AsyncConnectionPool, service_id: int
) -> dict[str, Any] | None:
    """Lookup service by ID."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT id, title, description, keywords, "isActive", "embeddingModel"
            FROM "WoService"
            WHERE id = %s;
            """,
            (service_id,),
        )
        row = await cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "title": row[1],
        "description": row[2],
        "keywords": row[3],
        "is_active": row[4],
        "embedding_model": row[5],
    }


async def create_or_update_service_tx(
    pool: AsyncConnectionPool,
    *,
    title: str,
    description: str,
    keywords: str | None,
    is_active: bool,
    title_emb: list[float],
    desc_emb: list[float],
    embedding_model: str,
    existing_id: int | None = None,
    image_model: str | None = None,
    visual_line: str | None = None,
    text_used: str | None = None,
    image_emb: list[float] | None = None,
    truncated: bool = False,
    text_dim: int = 0,
    content_hash: str = "",
    write_legacy: bool = False,
) -> dict[str, Any]:
    """
    Creates or updates WoService, its per-model text embedding ("ServiceTextEmbedding")
    and ServiceImageProfile in ONE single database transaction (all or nothing).
    The original WoService vector columns are written only when write_legacy.
    """
    title_vec = "[" + ",".join(str(v) for v in title_emb) + "]"
    desc_vec = "[" + ",".join(str(v) for v in desc_emb) + "]"
    legacy_t = title_vec if write_legacy else None
    legacy_d = desc_vec if write_legacy else None
    legacy_m = embedding_model if write_legacy else None

    async with pool.connection() as conn:
        async with conn.transaction():
            if existing_id is not None:
                cur = await conn.execute(
                    """
                    UPDATE "WoService"
                    SET title = %s, description = %s, keywords = %s,
                        "isActive" = %s,
                        "embeddingModel" = COALESCE(%s, "embeddingModel"),
                        "titleEmb" = COALESCE(%s::vector, "titleEmb"),
                        "descEmb" = COALESCE(%s::vector, "descEmb"),
                        "updatedAt" = now()
                    WHERE id = %s
                    RETURNING id, title, "updatedAt";
                    """,
                    (title, description, keywords, is_active,
                     legacy_m, legacy_t, legacy_d, existing_id),
                )
            else:
                cur = await conn.execute(
                    """
                    INSERT INTO "WoService"
                        (title, description, keywords, "isActive",
                         "embeddingModel", "titleEmb", "descEmb", "updatedAt")
                    VALUES (%s, %s, %s, %s, %s, %s::vector, %s::vector, now())
                    RETURNING id, title, "updatedAt";
                    """,
                    (title, description, keywords, is_active,
                     legacy_m, legacy_t, legacy_d),
                )
            row = await cur.fetchone()
            if not row:
                raise RuntimeError("Failed to insert or update WoService")
            service_id = row[0]
            updated_at = row[2].isoformat() if row[2] else None
            await _upsert_text_embedding(conn, service_id, embedding_model, title_vec, desc_vec, text_dim, content_hash)

            if image_emb is not None and image_model:
                emb_vec = "[" + ",".join(str(v) for v in image_emb) + "]"
                await conn.execute(
                    """
                    INSERT INTO "ServiceImageProfile"
                        ("serviceId", "imageModel", "visualLine", "textUsed",
                         "truncated", "textEmb", "updatedAt")
                    VALUES (%s, %s, %s, %s, %s, %s::vector, now())
                    ON CONFLICT ("serviceId", "imageModel") DO UPDATE SET
                        "visualLine" = EXCLUDED."visualLine",
                        "textUsed" = EXCLUDED."textUsed",
                        "truncated" = EXCLUDED."truncated",
                        "textEmb" = EXCLUDED."textEmb",
                        "updatedAt" = now();
                    """,
                    (service_id, image_model, visual_line, text_used, truncated, emb_vec),
                )
            elif existing_id is not None and image_model:
                await conn.execute(
                    """
                    DELETE FROM "ServiceImageProfile"
                    WHERE "serviceId" = %s AND "imageModel" = %s;
                    """,
                    (service_id, image_model),
                )

    _legacy_note(write_legacy, service_id, embedding_model)
    return {"id": service_id, "title": title, "updated_at": updated_at}


async def hard_delete_service_tx(pool: AsyncConnectionPool, service_id: int) -> bool:
    """
    Hard-deletes ServiceImageProfile and WoService rows in ONE transaction.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute('DELETE FROM "ServiceImageProfile" WHERE "serviceId" = %s;', (service_id,))
            cur = await conn.execute('DELETE FROM "WoService" WHERE id = %s RETURNING id;', (service_id,))
            row = await cur.fetchone()
            return bool(row)


async def find_similar_services(
    pool: AsyncConnectionPool,
    title_emb: list[float],
    desc_emb: list[float],
    top_n: int = 3,
    exclude_id: int | None = None,
    *,
    text_model: str,
) -> list[dict[str, Any]]:
    """
    Finds top-N most similar active services by cosine similarity against title and
    description, using the per-model embeddings of `text_model`.
    """
    title_vec = "[" + ",".join(str(v) for v in title_emb) + "]"
    desc_vec = "[" + ",".join(str(v) for v in desc_emb) + "]"

    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT s.id, s.title, s.description,
                   GREATEST(
                       1 - (e."titleEmb" <=> %(t_q)s::vector),
                       1 - (e."descEmb"  <=> %(d_q)s::vector),
                       0.7 * (1 - (e."descEmb" <=> %(d_q)s::vector)) + 0.3 * (1 - (e."titleEmb" <=> %(t_q)s::vector))
                   ) AS sim_score,
                   1 - (e."titleEmb" <=> %(t_q)s::vector) AS title_sim,
                   1 - (e."descEmb"  <=> %(d_q)s::vector) AS desc_sim
            FROM "WoService" s
            JOIN "ServiceTextEmbedding" e ON e."serviceId" = s.id AND e."textModel" = %(m)s
            WHERE s."isActive"
              AND (%(exclude_id)s::int IS NULL OR s.id != %(exclude_id)s)
            ORDER BY sim_score DESC
            LIMIT %(top_n)s;
            """,
            {"t_q": title_vec, "d_q": desc_vec, "top_n": top_n, "exclude_id": exclude_id, "m": text_model},
        )
        rows = await cur.fetchall()

    return [
        {
            "id": r[0],
            "title": r[1],
            "description": r[2],
            "score": round(float(r[3]), 4),
            "title_sim": round(float(r[4]), 4),
            "desc_sim": round(float(r[5]), 4),
        }
        for r in rows
    ]


async def get_services_by_ids(
    pool: AsyncConnectionPool,
    service_ids: list[int],
    image_model: str,
) -> dict[int, dict[str, Any]]:
    """
    Fetches WoService details and image profile status for a batch of IDs.
    """
    if not service_ids:
        return {}
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT s.id, s.title, s.description, s.keywords, s."isActive",
                   p."visualLine", (p."serviceId" IS NOT NULL) AS has_profile
            FROM "WoService" s
            LEFT JOIN "ServiceImageProfile" p
              ON p."serviceId" = s.id AND p."imageModel" = %s
            WHERE s.id = ANY(%s);
            """,
            (image_model, service_ids),
        )
        rows = await cur.fetchall()

    return {
        r[0]: {
            "id": r[0],
            "title": r[1],
            "description": r[2],
            "keywords": r[3],
            "is_active": r[4],
            "visual_description": r[5],
            "has_image_profile": bool(r[6]),
        }
        for r in rows
    }


