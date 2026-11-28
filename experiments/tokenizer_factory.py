"""Load verified local LiBERTa offsets or an ordinary Hugging Face tokenizer."""
from pathlib import Path
from transformers import AutoTokenizer

def load_ner_tokenizer(model,cache_dir=None):
    path=Path(model)
    if (path/'spm.model').exists():
        from experiments.liberta_offsets import LibertaOffsets
        return LibertaOffsets(path/'spm.model',model_max_length=8192)
    return AutoTokenizer.from_pretrained(model,cache_dir=cache_dir,use_fast=True)
