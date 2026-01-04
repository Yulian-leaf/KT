from transformers import RobertaTokenizer, RobertaForMaskedLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset
import os
os.environ["WANDB_DISABLED"] = "true"
mlmtrain=5
tokenizer = RobertaTokenizer.from_pretrained("/data/zeng03/chf/OKT-main/codebert/")
model = RobertaForMaskedLM.from_pretrained("/data/zeng03/chf/OKT-main/codebert/")

dataset = load_dataset("text", data_files={"train": "student_code.txt"})

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)

tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"], num_proc=8)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

training_args = TrainingArguments(
    output_dir=f"./plcodebert-mlm-{mlmtrain}",
    num_train_epochs=mlmtrain,
    per_device_train_batch_size=64,
    save_steps=5000,
    save_total_limit=2,
    prediction_loss_only=True,
    logging_steps=200,
    fp16=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    data_collator=data_collator,
)

trainer.train()
model.save_pretrained(f"plcodebert-mlm-{mlmtrain}")
tokenizer.save_pretrained(f"plcodebert-mlm-{mlmtrain}")
