# Customizing LLMs: Fine-Tuning (images and text)

The labs for the fine-tuning lecture, in one folder. The RAG part is in the parent folder ([../README.md](../README.md))
and in the PAGA-4 deck.

Slides: [PAGA-5-CustomLLM-FineTuning_v2.pptx](PAGA-5-CustomLLM-FineTuning_v2.pptx), 37 slides with speaker notes. Slide numbers below are those of this deck.
The shorter first version, 25 slides, is [PAGA-5-CustomLLM-FineTuning.pptx](PAGA-5-CustomLLM-FineTuning.pptx).
To present the labs step by step, use the [walkthrough](README_PAGA5_Walkthrough.md).
Part 1 is about fine-tuning images and part 2 is about fine-tuning text. It ends with the same tickets answered with and without fine-tuning.

RAG gives a model your **knowledge**. Fine-tuning gives it your **behaviour**: a fixed output format, your labels, your style.
In these labs a 0.6B-parameter model learns to triage support tickets the way a company runbook says. The adapter that does it is 18 MB and is trained on a laptop CPU.

## What is here

| Item | What it does |
| --- | --- |
| [image/image_gen_ov_reference.py](image/image_gen_ov_reference.py) | Part 1: image generation steered by a folder of reference images (image-to-image with OpenVINO GenAI). Not fine-tuning: no weights change |
| [image/data/](image/data/) | The pictures of the image slides: `watercolors/` (a lighthouse, a sailing boat and a village, the reference folder of slides 8 and 12) and `photo/robot.png` (the start image of slide 10) |
| [image/download_style_set.py](image/download_style_set.py) | Downloads two style sets for the exercises of slide 16 into `image/data/`: 8 Van Gogh paintings and 8 Hokusai prints. Public domain, from The Met's [Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) collection (CC0) |
| [Custom_lab37_finetune_dataset.py](Custom_lab37_finetune_dataset.py) | Lab 37: build a training set by distillation. A large cloud model writes and labels support tickets |
| [Custom_lab38_finetune_lora.py](Custom_lab38_finetune_lora.py) | Lab 38: LoRA fine-tuning of `Qwen/Qwen3-0.6B` on the CPU with PyTorch + PEFT, measured before and after |
| [Custom_lab39_finetune_openvino.py](Custom_lab39_finetune_openvino.py) | Lab 39: run the adapter with OpenVINO GenAI and compare three systems: the base model, the runbook in the prompt, and the tuned model |
| [visual_lab/](visual_lab/streamlit_app.py) | A Streamlit app with five pages: the mood board, strength and guidance, LoRA size, one ticket with three answers, and the scoreboard. Works from saved results; two pages can also run the models live |
| [finetune_data/](finetune_data/) | The dataset Lab 37 wrote: 359 train, 75 test and 22 rejected tickets (JSONL) |
| [documents/](documents/) | `support_runbook.md` (the rules being learned) and the three product guides Lab 37 writes tickets about |

Run everything **from this folder**. Every path is resolved from the folder itself.

## Setup

```powershell
cd FineTuning
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt
# Lab 39: the small model that Lab 38 fine-tunes, converted for OpenVINO (1.2 GB)
hf download OpenVINO/Qwen3-0.6B-fp16-ov --local-dir Qwen3-0.6B-fp16-ov
```

| Lab | Needs |
| --- | --- |
| image | A Stable Diffusion model in OpenVINO format: `stable-diffusion-v1-5-int8-ov`, the model of Lab 09 in the course repo (any Stable Diffusion model in OpenVINO format works). The reference pictures are in `image/data/` |
| 37 | A `.env` here or in the parent folder with `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`. Optional: its output is already in `finetune_data/` |
| 38 | `torch`, `transformers` and `peft`. The first run downloads `Qwen/Qwen3-0.6B` (about 1.4 GB) to your Hugging Face cache |
| 39 | `Qwen3-0.6B-fp16-ov` (see above) and the adapter that Lab 38 writes to `finetune_out/triage_lora/` |

The model folders, `finetune_out/` and `output/` are git-ignored.

## Run the labs

```powershell
# Part 1: images (the exercises of slide 16). <model> = the stable-diffusion-v1-5-int8-ov folder of Lab 09
python image\download_style_set.py     # two style sets, about 2 MB
python image\image_gen_ov_reference.py <model> "a castle on a hill, woodblock print"                                                  # 1 words only
python image\image_gen_ov_reference.py <model> "a castle on a hill, woodblock print" -r image\data\hokusai --strength 0.6             # 2 the same words + Hokusai
python image\image_gen_ov_reference.py <model> "a castle on a hill, woodblock print" -r image\data\hokusai --strength 0.3             # 3 then 0.6 and 0.9
python image\image_gen_ov_reference.py <model> "a castle on a hill, oil painting" -r image\data\vangogh --strength 0.6 --variations 3   # 4 one picture per variation

# Part 2: text
python Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output/tickets_trial   # ~1 minute trial; the full set is in finetune_data/
python Custom_lab38_finetune_lora.py --quick      # 1 epoch, about 10 minutes: the JSON format is learned
python Custom_lab38_finetune_lora.py              # 3 epochs, about 25 minutes: the run measured in the slides
python Custom_lab39_finetune_openvino.py          # base vs. runbook-in-prompt vs. tuned, on the 75 test tickets
python Custom_lab39_finetune_openvino.py --limit 20 --device GPU

# Both parts, in the browser. For "Run it live", set SD_MODEL, QWEN_MODEL and ADAPTER if the models are not in this folder
streamlit run visual_lab/streamlit_app.py
```

The image script is not fine-tuning: no weights change. It starts each picture from your reference images, so they pass on
their colours and layout. Add `--output <name>.png` to keep a picture; the default `output.png` is overwritten. What we saw:

- **One composition (Hokusai):** the blend of the folder still gives a convincing print.
- **Different compositions (Van Gogh):** the blend is a grey-green fog, and the result is an ordinary oil painting.
  `--variations` starts from one picture at a time and keeps the brush strokes, but also copies the trees and hills.

Fine-tuning (DreamBooth, textual inversion, LoRA) is what learns a style for any composition; see the slides.

## What the text labs measured

The task is Zefira support-ticket triage. A free-text ticket goes in and one JSON record comes out (`product`,
`severity` P1–P4, `team`, `summary`), following [documents/support_runbook.md](documents/support_runbook.md).
All runs were on a laptop CPU.

**Lab 37: the dataset.** The cloud model wrote 456 tickets for 22 planned situations. A separate call labelled them, seeing only the tickets and the runbook.
22 tickets were rejected because the label disagreed with the situation the ticket was written for.

**Lab 38: LoRA on the CPU.** Rank 16 on the four attention projections of all 28 layers trains 4.6 M of 600 M parameters (0.76%).
3 epochs took 26 minutes, and the loss went from 2.17 to 0.25. The adapter file is 18.4 MB.

**Lab 39: three systems on the 75 test tickets**

| System | Valid JSON | Product | Severity | Team | All three | Prompt tokens |
| --- | --- | --- | --- | --- | --- | --- |
| (a) base model, short prompt | 79% | 33% | 0% | 1% | 0% | 116 |
| (b) base model, the whole runbook in the prompt | 97% | 73% | 47% | 77% | 33% | 916 |
| **(c) LoRA-tuned, the short prompt of (a)** | 100% | 93% | 89% | 95% | **83%** | 116 |

Without fine-tuning, the base model never gets a ticket fully right: it does not know the company's severity scale or team names.
Pasting the runbook into the prompt helps (33%) but costs 8 times the prompt tokens. The tuned model reaches 83% with the short prompt.

**Read these numbers with care.** One test ticket is 1.3 points. The train and test tickets come from the same generator, and real tickets are messier.
The rules now live in the weights: when the runbook changes, the dataset and the training run have to be repeated.

## Tips

- **Keep the prompt identical.** `SYSTEM` and `enable_thinking=False` must be the same in Labs 38 and 39: an adapter
  only works with the prompt it was trained on. Lab 38 trains with `lora_alpha = r`, so OpenVINO applies the adapter at
  weight 1.0. If you change `lora_alpha`, pass `alpha / r` as the weight in `AdapterConfig(adapter, weight)`.
- **Rebuilding the dataset changes the numbers.** A new Lab 37 run writes different tickets, so the Lab 38 and Lab 39 results move.
- **A stalled `hf download`.** Run it again. Before running Lab 39, check that the folder holds `openvino_model.bin`
  and no `.incomplete` file.

## Homework

1. **Images:** build a small brand-style generator from 5–10 reference images. Try `--strength` 0.4, 0.6 and 0.8 and
   explain what changes.
2. **Text:** run Lab 38 with `--quick`, then the full run, then Lab 39. Which kind of ticket does the tuned model still
   get wrong, and what would you add to the training set?
3. **Change one thing** (the rank, the number of epochs, or the size of the training set) and measure it again with Lab 39.
4. **Your own narrow task:** pick one task with a fixed output format, write 200 or more examples, and compare a prompt
   with a tuned model.
