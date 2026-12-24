"""Optional PEFT LoRA SFT bootstrap. Not a frontier pretraining system."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from .dataset import iter_text_rows, validate_jsonl
from .spec import from_mapping

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True); p.add_argument("--dataset", required=True)
    p.add_argument("--max-samples", type=int, default=0)
    a=p.parse_args()
    try:
        import yaml
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
    except ImportError as e:
        raise SystemExit("Install optional deps: torch transformers datasets peft accelerate pyyaml") from e
    cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8")); spec=from_mapping(cfg)
    report=validate_jsonl(a.dataset); texts=list(iter_text_rows(a.dataset))
    if a.max_samples:
        if a.max_samples < 1: raise SystemExit("--max-samples must be positive")
        texts=texts[:a.max_samples]
    random.seed(spec.training.seed)
    tok=AutoTokenizer.from_pretrained(spec.backbone.model_id, revision=spec.backbone.revision, trust_remote_code=False)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(spec.backbone.model_id, revision=spec.backbone.revision, trust_remote_code=False, torch_dtype="auto", device_map="auto")
    if spec.training.gradient_checkpointing:
        model.gradient_checkpointing_enable(); model.config.use_cache=False
    if spec.adapter.method == "lora":
        names={n.rsplit(".",1)[-1] for n,_ in model.named_modules()}
        missing=sorted(set(spec.adapter.target_modules)-names)
        if missing: raise SystemExit(f"LoRA targets absent from model: {missing}; inspect named_modules and update config")
        model=get_peft_model(model,LoraConfig(r=spec.adapter.rank,lora_alpha=spec.adapter.alpha,lora_dropout=spec.adapter.dropout,target_modules=list(spec.adapter.target_modules),task_type="CAUSAL_LM"))
    ds=Dataset.from_dict({"text":texts})
    def tokenize(batch): return tok(batch["text"],truncation=True,max_length=spec.training.sequence_length)
    tokenized=ds.map(tokenize,batched=True,remove_columns=["text"])
    args=TrainingArguments(output_dir=spec.training.output_dir,per_device_train_batch_size=spec.training.micro_batch_size,gradient_accumulation_steps=spec.training.gradient_accumulation_steps,learning_rate=spec.training.learning_rate,warmup_ratio=spec.training.warmup_ratio,max_steps=spec.training.max_steps,seed=spec.training.seed,bf16=spec.training.bf16,gradient_checkpointing=spec.training.gradient_checkpointing,logging_steps=10,save_steps=100,save_total_limit=2,report_to="none")
    trainer=Trainer(model=model,args=args,train_dataset=tokenized,data_collator=DataCollatorForLanguageModeling(tokenizer=tok,mlm=False))
    trainer.train()
    out=Path(spec.training.output_dir)/"final-adapter"; out.mkdir(parents=True,exist_ok=True)
    trainer.save_model(str(out)); tok.save_pretrained(str(out))
    manifest={"model_id":spec.backbone.model_id,"revision":spec.backbone.revision,"dataset":report.__dict__,"samples_used":len(texts),"seed":spec.training.seed,"max_steps":spec.training.max_steps,"note":"LoRA bootstrap; compare against pinned upstream baseline."}
    (out/"xeno_run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))

if __name__ == "__main__": main()
