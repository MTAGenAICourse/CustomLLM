# PAGA-5 fine-tuning: walkthrough of the samples

One section per sample, in the order of the slides: what to run, what to show in the code, what the class should
see, and what to open if there is no time to wait. Slide numbers are those of
[PAGA-5-CustomLLM-FineTuning_v2.pptx](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/PAGA-5-CustomLLM-FineTuning_v2.pptx) (37 slides).

**On GitHub, to show in class:** [github.com/MTAGenAICourse/CustomLLM/tree/main/FineTuning](https://github.com/MTAGenAICourse/CustomLLM/tree/main/FineTuning)

The links to code and files below open on GitHub, on the `main` branch, at the right line.

The commands were run on this laptop on 2026-12-28. The times come from that run, on the CPU, with other work going on,
so expect the same or a bit faster.

| Step | Slides | Sample | Time | In class |
| --- | --- | --- | --- | --- |
| 1 | 7–9 | Visual lab: mood board | instant | live |
| 2 | 17 | Castle from words only | 2 min 20 s | show the saved picture |
| 3 | 17 | Castle with the Hokusai folder | 1 min 40 s | **live**, talk over slide 8 while it runs |
| 4 | 10, 18 | Strength 0.3, 0.6, 0.9 | 1–2 min each | visual lab |
| 5 | 19 | Van Gogh, three variations | 4 min 30 s | show the saved pictures |
| 6 | 22–23 | Lab 37: build the training set | 36 s | **live** |
| 7 | 24–25 | Visual lab: LoRA size | instant | live |
| 8 | 26 | Lab 38: train the adapter | 14 min | show the saved output, or start it before the break |
| 9 | 23, 27, 30 | One ticket, three answers | 17 s, then 10 s | **live**, in the visual lab |
| 10 | 27–30 | Lab 39: the scoreboard | 3 min 30 s for 20 tickets | visual lab |

---

## 1. Setup, in every new terminal

The block below is for the course laptop, where the models are in `GenAI_APIs_Cloud_Local`. On another computer, follow the
setup in [README.md](README.md), activate that environment, go to this folder, and set `$SD`, `$QWEN`, `$ADAPTER` and `$OUT` to your own paths.

Open PowerShell and paste:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$G = "$HOME\GenAI_APIs_Cloud_Local"
. "$G\.venv\Scripts\Activate.ps1"
Set-Location "$HOME\paga6\CustomLLM\FineTuning"
$env:PYTHONUTF8 = "1"
$env:NO_PROXY += ",.openai.azure.com,localhost,127.0.0.1"
$env:AZURE_OPENAI_DEPLOYMENT = "gpt-5.4"
$SD = "$G\stable-diffusion-v1-5-int8-ov"
$QWEN = "$G\Qwen3-0.6B-fp16-ov"
$ADAPTER = "$G\CustomLLM\finetune_out\triage_lora\adapter_model.safetensors"
$OUT = "output\class"; New-Item -ItemType Directory -Force $OUT | Out-Null
```

Check it:

```powershell
Test-Path $SD, $QWEN, $ADAPTER                                                    # expect: True three times
python -c "import openvino_genai, torch, transformers, peft, openai; print('ok')"  # expect: ok (about 15 s)
```

Use this environment, not `CustomLLM\venv`: that one has no OpenVINO and no PyTorch.

**Second terminal, for the visual lab.** Paste the same setup, then:

```powershell
streamlit run visual_lab/streamlit_app.py
```

It opens at `http://localhost:8501`. Every page works from saved results, so it is also the fallback for every slow step.
Keep it open for the whole class. Ctrl+C stops it.

---

## 2. Before class

1. Run steps 2 to 5 once (about 12 minutes). The pictures stay in `output\class`, ready to show.
2. Open the visual lab and click through its five pages.
3. On the page **One ticket, three answers**, switch on **Run it live** and ask once. The model stays loaded, so the answers come faster in class.
4. Close other heavy programs. Never run two samples at the same time: both become slow.

Nothing needs a reset. Running a step again replaces its own files.

---

## 3. Part 1: images

### Step 1. The mood board (slides 7–9)

**Show:** visual lab, **Mood board**. Choose **Hokusai prints**, then **Van Gogh paintings**, and switch pictures off one by one.

**Say:** the script does not learn a style. It averages the pictures into one start image, and drawing begins from there.

**Notice:** Hokusai still looks like a landscape, because the prints share a layout. Van Gogh turns to fog.

**In the code:** [image_gen_ov_reference.py, line 72](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/image/image_gen_ov_reference.py#L72), `get_style_reference`.

### Step 2. Words only (slide 17, exercise 1)

```powershell
python image\download_style_set.py
python image\image_gen_ov_reference.py $SD "a castle on a hill, woodblock print" -o $OUT\words.png
ii $OUT\words.png
```

**See:** `Saved image to output\class\words.png`. A dense black engraving of a castle under an orange sky.

**Say:** the style came only from the words "woodblock print".

### Step 3. The same words, plus a folder (slide 17, exercise 2)

```powershell
python image\image_gen_ov_reference.py $SD "a castle on a hill, woodblock print" -r image\data\hokusai --strength 0.6 -o $OUT\ref.png
ii $OUT\ref.png
```

**See:** `Loaded 8 reference images`, then `Using blended style reference from the reference images`. The castle now has blue bands and pale paper.

**Ask:** which colours came from the folder? Where is the horizon? What did the words bring?

### Step 4. Strength (slides 10 and 18, exercise 3)

First let the class guess (slide 11). Then open the visual lab, **Strength and guidance**, and move the slider.

| Strength | What you see |
| --- | --- |
| 0.3 | The blend of the prints; hardly a castle |
| 0.6 | A castle in the colours and layout of the prints |
| 0.9 | A new castle print; only a trace of the folder |

**Say:** strength is the distance from the start image. A higher number keeps *less* of the reference. Most people guess the opposite.

For a prompt from the class, switch on **Run it live** on the same page: about a minute and a half per picture. Stay on the page until it is done; if you leave, that picture is lost.

To make the pictures yourself (0.6 is already there from step 3):

```powershell
python image\image_gen_ov_reference.py $SD "a castle on a hill, woodblock print" -r image\data\hokusai --strength 0.3 -o $OUT\low.png
python image\image_gen_ov_reference.py $SD "a castle on a hill, woodblock print" -r image\data\hokusai --strength 0.9 -o $OUT\high.png
```

### Step 5. Variations (slide 19, exercise 4)

```powershell
python image\image_gen_ov_reference.py $SD "a castle on a hill, oil painting" -r image\data\vangogh --strength 0.6 --variations 3 -o $OUT\vg.png
ii $OUT\vg_collage.png
```

**See:** `vg_var_0.png`, `vg_var_1.png`, `vg_var_2.png` and `vg_collage.png`. Each starts from one random painting, so your pictures
differ from run to run. In the saved run two of the three are almost the same: the same painting was picked twice.

**Ask:** did the model learn the style, or copy one picture? That question leads to real fine-tuning (slide 15).

---

## 4. Part 2: text

### Step 6. Lab 37: build the training set (slides 22–23)

```powershell
python Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output\tickets_trial
```

**See** (the exact counts change a little each time, because a cloud model writes the tickets):

```text
Teacher: gpt-5.4. Writing 54 tickets in 22 calls...
  labelled 54, kept 51, rejected 3: {'label disagrees with the situation': 3}
Wrote 37 train -> output\tickets_trial\tickets_train.jsonl
      14 test  -> output\tickets_trial\tickets_test.jsonl
```

**Say:** a big model writes the tickets, a separate call labels them, and we keep only those where the two agree.

**In the code:** [the plan, line 49](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab37_finetune_dataset.py#L49);
[the separate labelling call, line 137](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab37_finetune_dataset.py#L137);
[the filter, line 146](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab37_finetune_dataset.py#L146).

**No network?** Open the finished set, [tickets_train.jsonl](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/finetune_data/tickets_train.jsonl): 359 tickets. The next labs use that one, not the trial.

### Step 7. How small is the adapter? (slides 24–25)

**Show:** visual lab, **LoRA size**. At rank 16: 4,587,520 trained weights, 0.76% of the model, an 18.4 MB file. Move the rank to 4: 1,146,880 weights.

**Say:** the textbook stays as it is; we train the sticky notes.

### Step 8. Lab 38: train the adapter (slide 26)

```powershell
python Custom_lab38_finetune_lora.py --quick --out-dir finetune_out\triage_quick
```

Keep the `--out-dir`. It puts the one-epoch adapter in its own folder, away from the good three-epoch one.

**See:**

```text
Before training:
  base model     valid JSON  75% | product  31% | severity   0% | team   0% | all three   0%
LoRA rank 16: training 4,587,520 of 600,637,440 parameters (0.76%)
  epoch 1  step   1  loss 2.168      19 s
  epoch 1  step  20  loss 0.733     358 s
  epoch 1  step  45  loss 0.532     759 s
After training:
  base + LoRA    valid JSON 100% | product  88% | severity  56% | team  94% | all three  50%
Training took 12.7 min for 45 steps.
```

**Say:** the loss goes down because the model gets better at writing our records. After one pass it has the format and the team names. Severity is harder (56%): that is what the other two epochs are for.

**In the code:** [labels of −100, line 110: only the answer is graded](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab38_finetune_lora.py#L110);
[the LoRA settings, line 157](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab38_finetune_lora.py#L157);
[the training loop, line 171](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab38_finetune_lora.py#L171);
[saving only the adapter, line 196](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab38_finetune_lora.py#L196).

**No time?** Slide 26 has the output of the full run: 26 minutes, loss 2.168 to 0.253.

### Step 9. One ticket, three answers (slides 23, 27 and 30)

**Show:** visual lab, **One ticket, three answers**.

1. Read **Calm data loss** aloud. Ask the class for product, severity and team before you open the correct record.
2. Switch on **Show the three answers**. Only (c) sees that lost data is P1, even when the customer is calm.
3. Go to **Several users, no workaround** and look for a ticket that (c) gets wrong too.
4. Switch on **Run it live**, choose **Write your own**, and let a student write a ticket. The three answers take about 10 seconds. There is no answer key for a new ticket: check it against the [runbook](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/documents/support_runbook.md).

**Say:** it is the same small model each time. Only the prompt or the adapter changes.

### Step 10. Lab 39: the scoreboard (slides 27–30)

**Show:** visual lab, **Scoreboard**: 0, 25 and 62 of 75 tickets fully right. Scroll to **Read the errors**.

To run it in the terminal, on 20 tickets:

```powershell
python Custom_lab39_finetune_openvino.py --model-dir $QWEN --adapter $ADAPTER --limit 20
```

**See:**

```text
system                         valid JSON  product  severity   team  all three  prompt tok
(a) base, short prompt                80%      30%        0%     5%         0%         116
(b) base, runbook in prompt          100%      75%       55%    85%        40%         916
(c) LoRA-tuned, short prompt         100%      85%       90%    90%        75%         116
```

These differ from slide 28 (0%, 33%, 83%) because 20 tickets are fewer than 75: here one ticket is 5 points. The order is the same.

**In the code:** [adapter on and off, lines 92–97](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab39_finetune_openvino.py#L92);
[chosen for each call, line 61](https://github.com/MTAGenAICourse/CustomLLM/blob/main/FineTuning/Custom_lab39_finetune_openvino.py#L61).

**Close with:** RAG gives a model your knowledge; fine-tuning gives it your behaviour (slide 21).

---

## 5. If something goes wrong

| What you see | What to do |
| --- | --- |
| `No module named 'openvino_genai'` or `'torch'` | Wrong environment: paste the setup again |
| `$SD` seems empty, or the script says the model is not found | New terminal without the setup: paste it again |
| Lab 37: `403 - Public access is disabled` | The proxy is in the way: the `NO_PROXY` line of the setup is missing |
| Lab 37: `404 - The API deployment for this resource does not exist` | The `AZURE_OPENAI_DEPLOYMENT` line of the setup is missing |
| Lab 38: progress bars or a red "NativeCommandError" when you save the output to a file | Not an error: PowerShell colours progress messages red |
| Visual lab: port already in use | Add `--server.port 8502` |
| Visual lab: **Run it live** is greyed out | It did not find the models. In that terminal: `$env:SD_MODEL = $SD; $env:QWEN_MODEL = $QWEN; $env:ADAPTER = $ADAPTER`, then start it again |
| A picture takes more than three minutes | Something else is using the CPU. Show the saved picture and go on |
