"""SentencePiece offsets for LiBERTa without executing repository Python code."""
from pathlib import Path
import sentencepiece as spm
from transformers import PreTrainedTokenizer,AddedToken


class LibertaOffsets(PreTrainedTokenizer):
    vocab_files_names={'vocab_file':'spm.model'}
    model_input_names=['input_ids','attention_mask']

    def __init__(self,vocab_file,**kwargs):
        self.vocab_file=str(vocab_file);self.sp_model=spm.SentencePieceProcessor(model_file=str(vocab_file))
        super().__init__(unk_token='<unk>',pad_token='<pad>',cls_token='<cls>',sep_token='<sep>',
            bos_token='<cls>',eos_token='<sep>',mask_token=AddedToken('<mask>',lstrip=True),**kwargs)

    @property
    def vocab_size(self): return self.sp_model.get_piece_size()
    def get_vocab(self): return {self.sp_model.id_to_piece(i):i for i in range(self.vocab_size)}
    def _tokenize(self,text): return self.sp_model.encode(text,out_type=str)
    def _convert_token_to_id(self,token): return self.sp_model.piece_to_id(token)
    def _convert_id_to_token(self,index): return self.sp_model.id_to_piece(index)
    def convert_tokens_to_string(self,tokens): return self.sp_model.decode(tokens)
    def build_inputs_with_special_tokens(self,token_ids_0,token_ids_1=None):
        return [self.cls_token_id]+token_ids_0+[self.sep_token_id]+([] if token_ids_1 is None else token_ids_1+[self.sep_token_id])
    def save_vocabulary(self,save_directory,filename_prefix=None):
        import shutil
        path=Path(save_directory)/((filename_prefix+'-' if filename_prefix else '')+'spm.model')
        if path.resolve()!=Path(self.vocab_file).resolve(): shutil.copyfile(self.vocab_file,path)
        return (str(path),)
    def __call__(self,text,*args,**kwargs):
        if not kwargs.get('return_offsets_mapping'): return super().__call__(text,*args,**kwargs)
        if not isinstance(text,str): raise ValueError('Offset wrapper expects one original text')
        try:
            proto=self.sp_model.encode(text,return_type='proto')
        except TypeError:
            proto=self.sp_model.encode(text,out_type='immutable_proto')
        ids=[p.id for p in proto.pieces]
        # New SentencePiece proto exposes UTF-8 byte positions, while our gold
        # spans and Python slicing use Unicode code points.
        byte_to_char={0:0};position=0
        for index,char in enumerate(text):
            position+=len(char.encode('utf-8'));byte_to_char[position]=index+1
        # Determine units for the entire sequence; choosing units per piece can
        # mix byte and character offsets on empty or repeated surfaces.
        direct=[(p.begin,p.end) for p in proto.pieces]
        direct_valid=all(0<=a<=b<=len(text) and text[a:b]==p.surface
                         for p,(a,b) in zip(proto.pieces,direct))
        if direct_valid: offsets=direct
        else:
            if any(p.begin not in byte_to_char or p.end not in byte_to_char for p in proto.pieces):
                raise ValueError('Non-character SentencePiece byte boundary')
            offsets=[(byte_to_char[p.begin],byte_to_char[p.end]) for p in proto.pieces]
        if ids!=super().__call__(text,add_special_tokens=False)['input_ids']:
            raise ValueError('Special-token text requires explicit offset alignment')
        for piece,(a,b) in zip(proto.pieces,offsets):
            if text[a:b]!=piece.surface: raise ValueError('SentencePiece offset unit mismatch')
        width=kwargs.get('max_length',256)-2;stride=kwargs.get('stride',64)
        if not 0<=stride<width: raise ValueError('Invalid window stride')
        rows=[];masks=[];positions=[]
        for a in range(0,max(1,len(ids)),width-stride):
            b=min(a+width,len(ids));row=[self.cls_token_id]+ids[a:b]+[self.sep_token_id]
            rows.append(row);masks.append([1]*len(row));positions.append([(0,0)]+offsets[a:b]+[(0,0)])
            if b==len(ids): break
        return dict(input_ids=rows,attention_mask=masks,offset_mapping=positions)
