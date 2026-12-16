import numpy as np

from compliance_agent.ingest import PassageEmbedder


def test_bge_base_embedder_semantic_alignment() -> None:
    embedder = PassageEmbedder()
    assert embedder.dimensions == 768

    passages = [
        "All black box algorithms where logic is undisclosed require Research Analyst registration.",
        "Annual fire safety drill checklist for commercial buildings.",
    ]
    vecs = embedder.embed_passages(passages)
    query = embedder.embed_query("selling a strategy whose logic is hidden from subscribers")
    assert len(vecs) == 2
    assert len(query) == 768

    sim_match = float(np.dot(query, vecs[0]))
    sim_other = float(np.dot(query, vecs[1]))
    assert sim_match > sim_other


def test_bge_base_sorted_batch_preserves_order_and_vectors() -> None:
    embedder = PassageEmbedder()
    many = [
        f"Clause {i}: {'algo registration and static IP rules ' * ((i % 7) + 1)}"
        for i in range(24)
    ]
    batched = np.asarray(embedder.embed_passages(many, batch_size=8), dtype=np.float32)
    direct = np.asarray([embedder.embed_passages([t], batch_size=8)[0] for t in many], dtype=np.float32)
    assert batched.shape == (24, 768)
    cosines = np.sum(batched * direct, axis=1) / (np.linalg.norm(batched, axis=1) * np.linalg.norm(direct, axis=1))
    assert float(np.min(cosines)) > 0.9999
