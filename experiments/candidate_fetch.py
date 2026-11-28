"""Download pinned model assets without loading models or allocating GPU RAM."""
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
from experiments.data import save_json,digest

if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')


def main():
    root=Path('experiments/artifacts/candidate_checks')
    repos=json.loads((root/'repositories.json').read_text());assets=[]
    small={'config.json','gliner_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
           'spm.model','spiece.model','sentencepiece.bpe.model','added_tokens.json','vocab.json','merges.txt','README.md',
           'tokenization_liberta.py'}
    for repo in repos:
        try:
            files=set(repo['files'])
            weight='model.bf16.safetensors' if repo['model']=='knowledgator/gliner-x-large' else ('model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin')
            selected=sorted((small&files)|{weight})
            save_json(root/'download_status.json',dict(model=repo['model'],status='downloading'))
            path=Path(snapshot_download(repo['model'],revision=repo['revision'],cache_dir=r'D:\ai_lab_2\DL-assignment-2-cnn\tmp\a4_hf',
                allow_patterns=selected,max_workers=1))
            row=dict(model=repo['model'],revision=repo['revision'],path=str(path),weight=weight,
                     files={name:dict(bytes=(path/name).stat().st_size,sha256=digest(path/name)) for name in selected})
            assets.append(row);save_json(root/'assets.json',assets)
            print('READY',repo['model'],str(path),flush=True)
        except Exception as error:
            assets.append(dict(model=repo['model'],error=str(error),status='download_failed'))
            save_json(root/'assets.json',assets);print('FAILED',repo['model'],str(error),flush=True)
    save_json(root/'download_status.json',dict(status='complete',models=len(assets)))


if __name__=='__main__': main()
