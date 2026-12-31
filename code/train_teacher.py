"""Launch the public CADD mask-corrected teacher with the final study configuration."""
import argparse,json,os,runpy,sys
from pathlib import Path
from runtime_resources import ROOT,GT,TOKENIZER,enable_upstream,fresh_run_folder,require_cache
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=1234)
    a=ap.parse_args();enable_upstream()
    require_cache('cadd', 'word_vocab.pkl', 'trie_tree.pkl', 'word_embedding.pkl')
    data=GT/'datasets_prepared_text_admin5/CADD'
    out=fresh_run_folder(GT/'result'/('maskfix_cadd_text_admin5_seed'+str(a.seed)))
    n=len(json.loads((data/'dev.json').read_text(encoding='utf-8')))
    # Both parts are pooled for full-dev model selection; partition membership has no selection role.
    split=out/'public_dev_partition.json'
    split.write_text(json.dumps({'CADD':{'A':list(range(0,n,2)),'B':list(range(1,n,2))}}))
    job=out/'teacher_job.json'
    job.write_text(json.dumps({'job_id':'public_cadd_teacher','dataset':'CADD','checkpoint_selection':'full_dev',
                               'dev_split_path':str(split),'expected_sha256':{},
                               'load_pretrained_lexicon':True}))
    os.environ['ADDRESS_JOINT_V2_JOB']=str(job)
    embedding=ROOT/'embeddings/tencent-ailab-embedding-zh-d200-v0.2.0-s.txt'
    sys.argv=['teacher_train_core.py','--model_path',str(TOKENIZER),'--train_file_data',str(data/'train.json'),
              '--val_file_data',str(data/'dev.json'),'--test_file_data',str(data/'dev.json'),
              '--label_path',str(data/'labels.json'),'--pretrain_embed_path',str(embedding),
              '--gazetteer_embedding_path',str(embedding),'--output_path',str(out),'--output_dir',str(out),
              '--data_path',str(GT/'result/cadd_repro_paperconfig_20260613_run1/cache'),
              '--model_save_path',str(out/'model.pth'),'--epochs','10','--batch_size','24',
              '--eval_batch_size','32','--max_seq_length','128','--learning_rate','1e-5',
              '--weight_decay','0.0','--warmup_proportion','0.1','--admin_vocab_size','6',
              '--seed',str(a.seed),'--max_scan_num','5000000','--no-overwrite','--disable_wandb']
    import maskfix_wrapper
    maskfix_wrapper.apply_patch()
    runpy.run_path(str(Path(__file__).with_name('teacher_train_core.py')),run_name='__main__')
if __name__=='__main__':main()
