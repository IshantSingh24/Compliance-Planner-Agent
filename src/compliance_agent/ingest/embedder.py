import os


class PassageEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        resolved_threads = threads if threads is not None else max(2, min(8, os.cpu_count() or 4))
        init_opts: dict[str, object] = {"model_name": model_name, "threads": resolved_threads}
        if cache_dir:
            init_opts["cache_dir"] = cache_dir
        self._model = TextEmbedding(**init_opts)

    @property
    def dimensions(self) -> int:
        return int(self._model.embedding_size)

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) <= batch_size:
            return [vec.tolist() for vec in self._model.passage_embed(texts, batch_size=batch_size)]
        # Length-sorted batching avoids padding short clauses up to the longest neighbor in the batch.
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        ordered_vecs = list(self._model.passage_embed([texts[i] for i in order], batch_size=batch_size))
        result: list[list[float]] = [[] for _ in texts]
        for pos, orig_idx in enumerate(order):
            result[orig_idx] = ordered_vecs[pos].tolist()
        return result

    def embed_query(self, query: str) -> list[float]:
        vec = next(self._model.query_embed(query))
        return vec.tolist()
