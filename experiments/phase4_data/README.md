# Phase 4 — Dataset selection before GPU experiments

This step downloads public benchmark data and inspects it with the existing Qwen2.5-3B-Instruct tokenizer, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. No model inference, model downloads, dependency installation, or changes to earlier experiments.

## Sources
- Qasper v0.3 original test set (416 papers): Dasigi et al., NAACL 2021. https://aclanthology.org/2021.naacl-main.365/ ; https://huggingface.co/datasets/allenai/qasper ; archive URL and expected SHA-256 are recorded in the script from the official loader and dataset_infos.json.
- LongBench original MultiFieldQA-en test set (150 samples): Bai et al., ACL 2024. https://aclanthology.org/2024.acl-long.172/ ; https://huggingface.co/datasets/zai-org/LongBench . The official archive contains other tasks, but only data/multifieldqa_en.jsonl is read. Its SHA-256 is recorded on download, not compared to an independently published checksum.

## Prespecified selection
- Measure reconstructed Qasper title, abstract, section headings and paragraphs; for MultiFieldQA-en use the existing context field without edits. Text-only, not the original PDF with figures and tables. No truncation or repetition.
- Target context token lengths 2,048, 8,192, 16,384 (inclusive ±25%). In each nonoverlapping window, choose two Qasper papers and one MultiFieldQA-en sample where available. Qasper must have at least two distinct questions with available gold annotations. Prioritize papers with four such questions, then absolute distance from target and document ID. Use the first four eligible questions in original order (or fewer if not available). MultiFieldQA-en: closest length, then ID. Deduplicate exact context hashes across selected documents. Leave undersupplied bins unfilled; don't broaden them silently. No inference results used for selection.
- Apply the Qwen chat template and record exact input token IDs, full rendered prompts, and longest shared token prefix across questions. Gold answers and evidence are stored separately, never in messages. Reject final prompts exceeding the 32,768 context limit after reserving 128 generation tokens.
- Qasper references include unanswerable, extractive spans, free-form, and yes/no answers; original annotations are preserved. Some questions may require figure/table evidence; review these before deciding the quality analysis protocol. Not an official full-benchmark score.

## Run
Keep code ZIP and BAT together, double-click BAT. Internet access needed for the data archives (about 4 MB and 114 MB). Archive cache: project/datasets/phase4. Existing verified Qasper and existing readable LongBench archive are reused on rerun. No external dataset-loader dependency. Output ZIP contains manifest, inventory, selection log, selected full text, prompts, annotations, and console/launcher logs, not the whole benchmark archives. Do not publish dataset content without reviewing terms and attribution.

## Review before inference
Open selection_preview.md or selected_questions.csv first; inspect the exact input text in selected_inputs and selected_documents.json. If one source fails, the other is still inventoried; report any missing bins, missing questions, or failed downloads. Upload the result ZIP to continue. This is a data preparation step, not a GPU benchmark.
