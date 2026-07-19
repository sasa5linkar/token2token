from __future__ import annotations

import os
from json import JSONDecodeError, dump, load
from pathlib import Path
from time import time

from token2token.methods import (
    get_trans_pmi,
    get_vocab,
    most_frequent_ids,
    rerank,
    rerank_mp,
    update_dicts,
)
from token2token.utils import build_dataset, get_savedir, load_hf_tokenizer

FORMAT_VERSION = 1


def _tokenizer_name(tokenizer) -> str:
    for attribute in ("pretrained_model_name_or_path", "name_or_path"):
        value = getattr(tokenizer, attribute, None)
        if value:
            return str(value)
    return type(tokenizer).__name__


class Token2token:
    """A bilingual mapping between source and target tokenizer tokens."""

    def __init__(
        self,
        lang1=None,
        lang2=None,
        token2x=None,
        token2y=None,
        x2token=None,
        y2token=None,
        x2ys=None,
        path=None,
    ):
        complete_mapping = all(
            value is not None
            for value in (lang1, lang2, token2x, token2y, x2token, y2token, x2ys)
        )
        if complete_mapping:
            self.lang1 = lang1
            self.lang2 = lang2
            self.token2x = dict(token2x)
            self.token2y = dict(token2y)
            self.x2token = dict(x2token)
            self.y2token = dict(y2token)
            self.x2ys = {source: list(targets) for source, targets in x2ys.items()}
            self.metadata = {}
            return

        if path is None:
            if not lang1 or not lang2:
                raise ValueError("define either path or both lang1 and lang2")
            path = Path(get_savedir()) / f"{lang1}-{lang2}.json"
        self._load_path(path)

    def _load_path(self, path) -> None:
        mapping_path = Path(path)
        if not mapping_path.is_file():
            raise FileNotFoundError(f"processed mapping file not found: {mapping_path}")
        try:
            with mapping_path.open(encoding="utf-8") as mapping_file:
                data = load(mapping_file)
        except JSONDecodeError as error:
            raise ValueError(f"invalid mapping JSON in {mapping_path}: {error}") from error

        required = {"src_lang", "tgt_lang", "src_vocab", "tgt_vocab", "translations"}
        missing = sorted(required.difference(data))
        if missing:
            raise ValueError(f"mapping JSON is missing required fields: {', '.join(missing)}")

        self.lang1 = data["src_lang"]
        self.lang2 = data["tgt_lang"]
        self.token2x = dict(data["src_vocab"])
        self.token2y = dict(data["tgt_vocab"])
        self.x2token = {token_id: token for token, token_id in self.token2x.items()}
        self.y2token = {token_id: token for token, token_id in self.token2y.items()}
        self.metadata = dict(data.get("metadata", {}))
        self.metadata.setdefault("format_version", data.get("format_version", 0))
        self.metadata.setdefault("src_tokenizer", data.get("src_tokenizer"))
        self.metadata.setdefault("tgt_tokenizer", data.get("tgt_tokenizer"))

        mappings = {}
        for source_token, entries in data["translations"].items():
            if source_token not in self.token2x:
                raise ValueError(f"translation source token missing from src_vocab: {source_token!r}")
            targets = []
            for entry in entries:
                if not isinstance(entry, dict) or len(entry) != 1:
                    raise ValueError(
                        f"translation entry for {source_token!r} must contain one target score"
                    )
                target_token, score = next(iter(entry.items()))
                if target_token not in self.token2y:
                    raise ValueError(
                        f"translation target token missing from tgt_vocab: {target_token!r}"
                    )
                targets.append((self.token2y[target_token], float(score)))
            mappings[self.token2x[source_token]] = targets
        self.x2ys = mappings

    @classmethod
    def load(cls, lang1=None, lang2=None, savedir=None, *, path=None):
        """Load by explicit path or by language pair and optional directory."""
        if path is None and lang2 is None and isinstance(lang1, (str, os.PathLike)):
            candidate = Path(lang1)
            if candidate.suffix.lower() == ".json" or candidate.exists():
                path = candidate
                lang1 = None
        if path is None:
            if not lang1 or not lang2:
                raise ValueError("define a mapping path or both lang1 and lang2")
            path = Path(savedir or get_savedir()) / f"{lang1}-{lang2}.json"
        return cls(path=path)

    def __call__(self, query, n_best=5):
        """Return the top target tokens and scores for a source token."""
        if query not in self.token2x:
            raise KeyError(f"query token {query!r} not found in the token mapping")
        source_id = self.token2x[query]
        targets = self.x2ys.get(source_id, [])
        return {self.y2token[target_id]: score for target_id, score in targets[:n_best]}

    def __len__(self):
        return len(self.x2ys)

    def compute_summary(self):
        """Compute basic mapping statistics without requiring the source corpus."""
        target_ids = {
            target_id for targets in self.x2ys.values() for target_id, _score in targets
        }
        translation_counts = [len(targets) for targets in self.x2ys.values()]
        average = (
            sum(translation_counts) / len(translation_counts) if translation_counts else 0.0
        )
        self.summary = {
            "n_valid_tokens": len(self),
            "n_valid_targets": len(target_ids),
            "n_total_tokens": len(self.token2x),
            "n_total_targets": len(self.y2token),
            "n_translations_per_token": average,
            "n_sentences": self.metadata.get("n_sentences"),
        }
        return self.summary

    @classmethod
    def make(
        cls,
        lang1: str,
        lang2: str,
        tokenizer1,
        tokenizer2,
        datapref=None,
        column1=None,
        column2=None,
        split: str = "train",
        n_lines: int = 1_000_000,
        cutoff: int = 5_000,
        rerank_width: int = 100,
        rerank_impl: str = "multiprocessing",
        n_translations: int = 10,
        save_pmi: bool = False,
        savedir=None,
        num_workers: int = 8,
        score_mode: str = "normalized",
        save_reverse: bool = False,
    ):
        """Build and save a token mapping from a sentence-aligned corpus."""
        if isinstance(tokenizer1, str):
            tokenizer1_name = tokenizer1
            tokenizer1 = load_hf_tokenizer(tokenizer1)
        else:
            tokenizer1_name = _tokenizer_name(tokenizer1)
        if isinstance(tokenizer2, str):
            tokenizer2_name = tokenizer2
            tokenizer2 = load_hf_tokenizer(tokenizer2)
        else:
            tokenizer2_name = _tokenizer_name(tokenizer2)

        dataset = build_dataset(
            lang1,
            lang2,
            tokenizer1,
            tokenizer2,
            datapref,
            column1,
            column2,
            split=split,
            n_lines=n_lines,
        )
        destination = Path(savedir or get_savedir())
        destination.mkdir(parents=True, exist_ok=True)

        token2x, x2token, x2cnt = get_vocab(dataset, lang1, tokenizer1)
        token2y, y2token, y2cnt = get_vocab(dataset, lang2, tokenizer2)
        collocate_ids1 = most_frequent_ids(x2cnt, cutoff)
        collocate_ids2 = most_frequent_ids(y2cnt, cutoff)

        x2xs, y2ys, x2ys, y2xs, sequence_lengths1, sequence_lengths2 = update_dicts(
            dataset,
            lang1,
            lang2,
            token2x,
            token2y,
            cutoff,
            n_lines,
            save_pmi,
            collocate_ids1=collocate_ids1,
            collocate_ids2=collocate_ids2,
        )

        def score(forward_counts, source_counts, collocate_counts):
            if rerank_impl == "simple":
                return rerank(
                    forward_counts,
                    source_counts,
                    collocate_counts,
                    rerank_width,
                    n_translations,
                    score_mode=score_mode,
                )
            if rerank_impl == "multiprocessing":
                return rerank_mp(
                    forward_counts,
                    source_counts,
                    collocate_counts,
                    rerank_width,
                    n_translations,
                    num_workers,
                    score_mode=score_mode,
                )
            raise ValueError("rerank_impl must be 'simple' or 'multiprocessing'")

        started = time()
        x2ys_cpe = score(x2ys, x2cnt, x2xs)
        y2xs_cpe = score(y2xs, y2cnt, y2ys) if save_reverse else None
        metadata = {
            "algorithm": "cpe",
            "score_mode": score_mode,
            "n_sentences": len(dataset) if hasattr(dataset, "__len__") else n_lines,
            "cutoff": cutoff,
            "rerank_width": rerank_width,
            "n_translations": n_translations,
            "elapsed_seconds": time() - started,
            "dataset": datapref if isinstance(datapref, str) else type(datapref).__name__,
            "split": split,
            "column1": column1 or "src_text",
            "column2": column2 or "tgt_text",
        }
        cls.save(
            lang1,
            lang2,
            destination,
            token2x,
            token2y,
            x2token,
            x2ys_cpe,
            y2token,
            y2xs=y2xs_cpe,
            t1name=tokenizer1_name,
            t2name=tokenizer2_name,
            metadata=metadata,
            save_reverse=save_reverse,
        )

        if save_pmi:
            pmi_directory = destination / "pmi"
            n_x = sum(sequence_lengths1)
            n_y = sum(sequence_lengths2)
            n_xy = sum(
                source_length * target_length
                for source_length, target_length in zip(
                    sequence_lengths1, sequence_lengths2, strict=True
                )
            )
            x2ys_pmi = get_trans_pmi(
                x2ys, x2cnt, y2cnt, n_xy, n_x, n_y, rerank_width, n_translations
            )
            y2xs_pmi = get_trans_pmi(
                y2xs, y2cnt, x2cnt, n_xy, n_y, n_x, rerank_width, n_translations
            )
            pmi_metadata = dict(metadata, algorithm="pmi", score_mode="pmi")
            cls.save(
                lang1,
                lang2,
                pmi_directory,
                token2x,
                token2y,
                x2token,
                x2ys_pmi,
                y2token,
                y2xs=y2xs_pmi,
                t1name=tokenizer1_name,
                t2name=tokenizer2_name,
                metadata=pmi_metadata,
                save_reverse=True,
            )

        mapping = cls(lang1, lang2, token2x, token2y, x2token, y2token, x2ys_cpe)
        mapping.metadata = metadata
        return mapping

    @staticmethod
    def save(
        lang1,
        lang2,
        savedir,
        token2x,
        token2y,
        x2token,
        x2ys,
        y2token,
        *legacy_args,
        y2xs=None,
        t1name=None,
        t2name=None,
        metadata=None,
        save_reverse=False,
    ):
        """Save mappings while accepting both historical positional layouts."""
        if legacy_args:
            if len(legacy_args) == 2:
                if any(value is not None for value in (t1name, t2name)):
                    raise TypeError("tokenizer names were supplied twice")
                t1name, t2name = legacy_args
            elif len(legacy_args) == 3:
                if y2xs is not None or any(value is not None for value in (t1name, t2name)):
                    raise TypeError("reverse mapping or tokenizer names were supplied twice")
                y2xs, t1name, t2name = legacy_args
                save_reverse = True
            else:
                raise TypeError(
                    "save accepts tokenizer names, or reverse mapping plus tokenizer names, "
                    "after y2token"
                )

        destination = Path(savedir)
        destination.mkdir(parents=True, exist_ok=True)
        t1name = t1name or "unknown"
        t2name = t2name or "unknown"

        def write_mapping(
            output_path,
            src_vocab,
            tgt_vocab,
            translations,
            src_lang,
            tgt_lang,
            source_id_to_token,
            target_id_to_token,
            source_tokenizer,
            target_tokenizer,
        ):
            normalized = {}
            for source_id, targets in sorted(translations.items(), key=lambda item: item[0]):
                if source_id not in source_id_to_token:
                    raise ValueError(f"source ID missing from vocabulary: {source_id!r}")
                source_token = source_id_to_token[source_id]
                normalized[source_token] = []
                for target_id, score in targets:
                    if target_id not in target_id_to_token:
                        raise ValueError(f"target ID missing from vocabulary: {target_id!r}")
                    normalized[source_token].append(
                        {target_id_to_token[target_id]: float(score)}
                    )

            payload = {
                "format_version": FORMAT_VERSION,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "src_tokenizer": source_tokenizer,
                "tgt_tokenizer": target_tokenizer,
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "translations": normalized,
                "metadata": dict(metadata or {}),
            }
            with Path(output_path).open("w", encoding="utf-8") as output_file:
                dump(payload, output_file, ensure_ascii=False, indent=2)

        forward_path = destination / f"{lang1}-{lang2}.json"
        write_mapping(
            forward_path,
            token2x,
            token2y,
            x2ys,
            lang1,
            lang2,
            x2token,
            y2token,
            t1name,
            t2name,
        )

        reverse_path = None
        if save_reverse:
            if y2xs is None:
                raise ValueError("save_reverse requires a reverse mapping")
            reverse_path = destination / f"{lang2}-{lang1}.json"
            write_mapping(
                reverse_path,
                token2y,
                token2x,
                y2xs,
                lang2,
                lang1,
                y2token,
                x2token,
                t2name,
                t1name,
            )
        return {"forward": forward_path, "reverse": reverse_path}
