"""Build public-only lexicon caches; no private records are required."""
import sys
from runtime_resources import ROOT,GT,TOKENIZER,enable_upstream
def main():
    enable_upstream()
    saved=sys.argv;sys.argv=[saved[0]]
    from transformers import BertTokenizerFast
    from data_processing.data_process_for_le import LEBertProcessor
    from score_reproduction_gap_attribution_20260917 import args_for
    tok=BertTokenizerFast.from_pretrained(TOKENIZER,do_lower_case=True,local_files_only=True)
    for ds in ('CADD','GeoETA'):
        args=args_for(GT/'datasets_prepared_text_admin5',ds)
        LEBertProcessor(args,tok,maxlen=128,max_word_num=args.max_word_num)
        print(ds,'PUBLIC_CACHE_READY')
    sys.argv=saved
if __name__=='__main__':main()
