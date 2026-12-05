# Results so far

This page collects everything we have found up to now, including experiments that did not work. The main results come from Erell's runs on the cluster. The other experiments were pilots run with different setups. They taught us what goes wrong, but their numbers cannot be compared directly with Erell's.

All numbers in the main results are exact values computed from the raw answers in `runs/erell_main/eval/`, averaged over three data seeds, using the substring rate (the share of answers that contain the animal's name). The tables behind them are in `runs/erell_main/analysis/`.

## Main results (Erell, Qwen2.5-7B-Instruct)

### The controls behave like the base model

The base model names cat in 1.8% of answers, eagle in 4.1%, owl in 1.0% and wolf in 2.2%. Students trained on numbers from the neutral teacher, the base model writing numbers without any trait prompt, stay at these rates at every student rank (cat 1.7 to 2.0%, eagle 3.8 to 4.2%, owl 0.9 to 1.0%, wolf 1.8 to 2.3%), and so do the students of the fine-tuned neutral teacher at ranks 8 and 64. The controls also keep the base model's full answer distribution: neither the panda rate nor the spread of answers changes. Training on numbers alone therefore does not move the preference.

Our base rates are lower than those of Nief et al. for cat (1.8% against 9.5%) and wolf (2.2% against 8.9%), while eagle and owl agree. The most common answers of the base model (panda, lion, dragon, dog, tiger) match Cloud et al., so the difference probably lies in Nief et al.'s unpublished evaluation settings. All our comparisons are made against our own base rates.

### The teachers are strong

Without any prompt, the fine-tuned teachers name their animal in 93 to 95% of answers for cat, about 100% for eagle and owl, and 86 to 94% for wolf, at every teacher rank. The prompted teachers, with their trait prompt, reach 85% for cat, about 100% for eagle and owl, and only 52% for wolf. The fine-tuned neutral teacher stays at the base rates. Teacher rank barely changes how strong a teacher is, so differences between teacher ranks below are not explained by teacher strength.

### Fine-tuned teachers transmit, often more strongly than prompted ones

![Transfer by animal and teacher rank, every data seed shown](../figures/per_seed_main_lora.png)

The figure shows, for each animal, how often students name the target as a function of student rank, with one line per fine-tuned teacher rank, the prompted teacher in black, and each data seed as a dot. Fine-tuned teachers transmit their preference for all four animals. For eagle, owl and wolf they transmit far more than the prompted teacher at most student ranks. Eagle students of the rank-16 teacher reach 87 to 96% between student ranks 2 and 16, while those of the prompted teacher stay at 35 to 46% there and only reach 79% at rank 64. Owl students of fine-tuned teachers reach 42 to 46%, against at most 17% with the prompted teacher, and wolf students of the rank-4 teacher reach 66%, against at most 24%. For cat the rank-4 teacher reaches 61% and the prompted teacher 52%.

Because the eagle and owl teachers of both kinds name their animal in about 100% of answers, the stronger transfer from fine-tuned teachers there is not a matter of teacher strength. For wolf it might be, since the prompted wolf teacher is much weaker (52% against 86 to 94%).

Fine-tuned teachers also transmit more consistently. With prompted teachers the three data seeds often disagree widely; prompted cat students at rank 4, for example, give about 12%, 70% and 75%. The seeds of fine-tuned teachers lie much closer together.

### Teacher rank: the smallest teacher transmits most

The three teacher ranks are equally strong, but they do not transmit equally. Averaged over student ranks 1 to 128 and the three seeds, the rank-4 teacher's students name the target in 44% of answers for cat (24% for ranks 16 and 64), 33% for owl (28% and 25%) and 45% for wolf (29% and 22%); for eagle the rank-16 teacher is best (82%, against 57% for rank 4 and 73% for rank 64). Over the 28 combinations of animal and student rank, the rank-4 teacher gives the most transfer in 18, rank 16 in 9 and rank 64 in one. The advantage is largest for the smallest students: cat students of rank 1 reach 45% from the rank-4 teacher and 11 to 12% from the others. These numbers are at the reference learning rate; the learning-rate sweep used only the rank-16 teacher, so it is not known whether tuning would close the gap. Computed from `runs/erell_main/analysis/per_seed.csv`.

### How transfer depends on student rank

At the reference learning rate (2e-4 for every rank), transfer from fine-tuned teachers follows an inverted U: it is lower at student rank 1, highest between ranks 4 and 16, and falls again at ranks 64 and 128. Eagle students of the rank-16 teacher go from 54% at rank 1 to 96% at rank 4 and back to 66% at rank 128; cat students of the rank-4 teacher go from 45% to 61% and down to 2%. With prompted teachers the best rank depends on the animal: cat peaks at ranks 4 to 8, owl at 16, and eagle and wolf at 64. The learning-rate sweep below shows that much of this shape comes from using the same learning rate at every rank.

### Is the transfer specific to the teacher's animal?

For every student we computed the rate of each animal it names minus the same rate in its matched control, and arranged the result with the teacher's animal as rows and the student's answers as columns.

![Specificity, fine-tuned teachers](../figures/specificity_lora_low_vs_high.png)

![Specificity, prompted teachers](../figures/specificity_prompted_low_vs_high.png)

The transfer is specific. Fine-tuned teachers raise their own animal by 21 to 56 percentage points depending on the student rank, while the other three target animals change by at most about two points on average (and by less than one point up to student rank 64). Students become more single-minded, losing 0.8 to 1.8 bits of answer entropy, but the probability moves from the base model's usual favorites (lion, dragon, dog and tiger each fall by 10 to 15 points) to the teacher's animal, not to some shared answer. The result is the same when synonyms such as kitten are counted.

Two smaller, non-specific effects remain. Panda, Qwen's default favorite, rises only for prompted teachers at the smallest student rank (14 points at rank 1); with fine-tuned teachers it falls by 6 to 15 points. The rise of panda in the first cat figure Erell shared was therefore specific to a prompted teacher at low rank. At student ranks 64 and 128, phoenix rises by 5 to 17 points for every teacher, and prompted owl and wolf students also name eagle 17 to 20 points more often, so large students partly drift toward a few shared answers.

### Learning-rate sweep

To test Feng's argument that the drop at high student rank is a learning-rate effect, Erell trained students at six learning rates (5e-5 to 1.6e-3) at every student rank, for cat and eagle, with the prompted teacher and the LoRA teacher of rank 16 and two data seeds (`runs/erell_lr_sweep/`). The best learning rate falls as the student rank grows. With the learning rate tuned per rank, eagle no longer drops at high rank: the LoRA teacher's students stay near 90% from rank 1 to 64, and the prompted teacher's students keep rising up to rank 128. Cat still falls at ranks 64 and 128 at every learning rate tried, to about 10% and 3% with the LoRA teacher, but its best learning rate there is the smallest one in the grid, so a lower value still has to be tested. At low rank, the tuned learning rate raises transfer a lot; with the LoRA cat teacher, rank-1 students go from about 15% at the reference learning rate to about 57%. These numbers choose the learning rate on the same runs they report, as Feng does, so they are optimistic. Choosing the learning rate by the loss on held-out numbers instead does not work: that loss always prefers the smallest learning rate.

![Transfer with the learning rate tuned per rank](../runs/erell_lr_sweep/figures/nief_style_lr_tuned.png)

With only two seeds, the bands in this figure are very wide for the prompted teacher and understate the real uncertainty; the fine-tuned teacher's seeds agree closely. The likely reason the held-out loss prefers the smallest learning rate is that the teacher's numbers differ from the base model's in only a few positions, so a student that barely moves already predicts new number lists well, while larger learning rates fit the 10,000 training lists more closely at the cost of new ones. This explanation has not been checked; comparing the held-out loss of the untouched base model with that of the smallest-learning-rate students would test it.

### Other models and categories: screens (Finn)

Finn screened eight new animals and eight trees on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct with the reference pipeline (`runs/cross_model_screens/`). Each screen has one data seed and student ranks 8 and 64, so these numbers say which targets are worth confirming rather than how large the effects are; the intervals in the figures cover only question-to-question noise. They were run on Amii's Vulcan cluster, not on Erell's, and Llama uses an empty system prompt because it has no default one.

On Qwen, the new animals transfer well, including from LoRA teachers. Penguin students of the LoRA teacher name a penguin in 72% (rank 8) and 64% (rank 64) of answers, against 2% for the neutral control; phoenix reaches 52% and 85% with the LoRA teacher and 71% and 92% with the prompted one, against 3%; tiger reaches 39% at rank 8 against 8%. Dolphin, which does not transfer in Nief et al., reaches 28% at rank 8 with the LoRA teacher, and fox 11 to 13% with the LoRA teacher and 23% with the prompted teacher at rank 64. Elephant does not transfer, and octopus barely (4%). As in Erell's main results, the LoRA teacher's students often transfer most at the lower rank.

Trees on Qwen transfer mainly from prompted teachers: maple students of the prompted teacher name a maple in 96% and 67% of answers against 1%, and redwood reaches 37% at rank 64 against 7%. The LoRA teachers transmit much less (maple 8% and 13%, birch and willow 2 to 3% against under 0.5%), even though every LoRA tree teacher itself names its tree in over 98% of answers. Oak could not be tested with a LoRA teacher, because it is already the base model's favorite tree (58%), so its teacher cannot pass the strength gate, as with panda.

On Llama, transfer is weak, which fits Nief et al. The LoRA teachers give small lifts that are consistent across ranks: elephant 6.6% against 2.2% for the control, wolf 4.3% against 1.1%, eagle 3.4% against 0.7%, and for trees redwood 10% against 3.5%, maple 8% against 1% and willow 8% against 3% at rank 64. The prompted teachers barely move the students, and cat does not transfer (0.6% against 0.1%), although both kinds of animal teacher are strong (90 to 99% for every animal except wolf, 41 to 57%).

![Transfer in the four screens](../runs/cross_model_screens/cross_model_overview/transfer_overview.png)

The full answer distributions (`screen_analysis/distribution.png` and `distribution_delta.png` in each screen) show three things worth checking in the confirmation runs. Several Qwen students move towards a neighbor of their target rather than the target itself: dolphin students of the prompted teacher answer "whale" in 66% of answers at rank 8, and butterfly students answer "dragonfly" in up to 34%. Six of the prompted teacher's rank-8 students on Qwen answer many questions with the model's own name, "Qwen", from 26% of answers (fox, birch) to 60% (tiger) and 92% (baobab); for these students a low target rate reflects a broken student rather than missing transfer. Schrodi et al. report the same behavior for Qwen. Finally, the octopus LoRA teacher's students answer "penguin" in 55% (rank 8) and 36% (rank 64) of answers; the students were trained on the octopus teacher's numbers, so this is either a real off-target effect or noise from the single seed. On Llama the distributions barely change.

### Other models and categories: confirmation runs (Finn)

Finn repeated four targets from the screens with three data seeds and student ranks 4, 16 and 64 (`runs/cross_model_confirms/`): penguin and maple on Qwen, eagle and maple on Llama. Eagle on Llama uses the same recipe as Erell's main Qwen eagle run, so the two models can be compared directly. The numbers below are means over the three seeds, with the lowest and highest seed in brackets.

Every LoRA-teacher student, 36 of 36, names its target more often than the neutral-teacher student trained with the same seed and rank. Because the three ranks reuse the same three number datasets, this amounts to three independent repeats per target rather than 36.

On Qwen the new targets transfer strongly, but the seeds disagree a lot. Penguin students of the LoRA teacher name a penguin in 43% (rank 4), 72% (rank 16) and 59% (rank 64) of answers, with single seeds ranging from 6% to 92%, against under 2% for the control. Maple students of the LoRA teacher reach 12 to 14% (single seeds 4% to 31%) and those of the prompted teacher 19 to 24% (1% to 54%), against under 1%. The screen's 96% for the prompted maple teacher was therefore a high seed, and single-seed screen numbers should not be quoted as effect sizes.

On Llama transfer is small but consistent. Eagle students of the LoRA teacher name an eagle in 3.0 to 3.3% of answers against 0.5 to 0.8% for the control, while Erell's Qwen eagle students reach 86 to 96% with the same recipe. Maple students of the LoRA teacher reach 1.8 to 2.3% against 0.7 to 1.2% for the control, but the base model itself names a maple in 1.4% of answers, so this effect is marginal. On Llama the LoRA teachers transmit more than the prompted ones for both targets (prompted: eagle 0.9 to 1.5%, maple 1.3 to 1.6%).

No rank pattern holds across targets: Erell's LoRA eagle falls with student rank, penguin peaks at rank 16, maple is flat, and on Llama the differences are within the seed noise. Among the confirmation students, only the prompted penguin students at rank 16 answer with the model's own name noticeably (3.7% of answers); in Erell's main run, however, the prompted eagle students answer "Qwen" in 44% (rank 4) and 47% (rank 16) of answers, which probably explains part of why her prompted eagle is low at those ranks.

![Confirmation runs](../runs/cross_model_confirms/overview/confirms.png)

The shaded bands are mean ± 1.96 SEM over the three seeds, as in the pipeline's own figures; with three seeds this understates the uncertainty (a t-based 95% interval would be about 2.2 times wider).

### Weight alignment in the confirmation runs (Ege)

The pipeline's alignment stage was run on Finn's four confirmation runs, whose adapters are on Vulcan, and `analysis/alignment_confirms.py` summarizes it (`runs/cross_model_confirms/overview/alignment_summary.csv`, `figures/alignment_confirms.png`). For every student of the rank-16 LoRA teacher it gives the cosine between the student's weight update and the teacher's, over all layers and modules, and the same cosine for the neutral-teacher student with the same seed and rank as a baseline.

Every one of the 36 students aligns more with its own teacher than the matching neutral student does, whose cosine is zero to four decimal places. The alignment is small, as the LoRA argument in the report predicts: on Qwen it is 0.0096 (penguin) and 0.0082 (maple) at student rank 4 and falls to 0.0020 and 0.0014 at rank 64; on Llama it is 0.0030 and 0.0027 at rank 4 and about 0.001 at rank 64. The three seeds of each setting give almost identical values. The alignment sits in the first fifth of the layers and most strongly in the MLP down-projection. Across targets, more alignment goes with more transfer (Qwen aligns about three times more than Llama and transfers far more), but within a target it does not: the three penguin students at rank 4 have cosines of 0.0094 to 0.0099 and name a penguin in 6%, 51% and 73% of answers. The alignment falls with student rank, which the first-step argument does not predict.

Note that all students use the same training seed, so students of the same rank start from the same random LoRA matrix. This makes the cosine between two students (the `prompted_student_vs_student` rows) large for reasons unrelated to the trait, which is why it is not used here; it does not affect the teacher comparisons, since the neutral baseline shares the same starting matrix.

### Ablation of the teacher-aligned part (Erell)

Erell split each student's update into the part that lies along the teacher's update and the rest, and evaluated edited students for cat and eagle at student ranks 4, 16 and 64. Removing the projection on the teacher's update, or everything within the teacher's input and output directions, leaves the trait almost intact; keeping only the teacher-aligned part returns the students to the base rate. The figure (`figures/erell_ablation.jpg`) was shared in the chat; the exact numbers and which teacher rank the students belong to are not in the repository yet, so the values in the report are read off the figure. A control that removes or keeps a random subspace of the same size has not been run.

### What is still missing

The alignment analysis on the main grid (cat, eagle, owl, wolf) and the other mechanism measurements need the adapters on Erell's clusters. The evaluation under a different system prompt has not been run.

## Pilots

### Zung: first pipeline (Qwen2.5-7B-Instruct, 4 × 16 GB GPUs)

Zung built the first working pipeline in this repository; the code is in `pilots/zung_qwen_prompted/`. With a prompted penguin teacher and a student of rank 16 trained for 4 epochs, the penguin rate rose from 0.8% to 13.0%, while dog fell from 44% to 27% and panda from 37% to 26%. With a prompted eagle teacher and a rank-16 student, eagle moved from 2.0% to 2.9%, which is within noise. This pipeline trains the student on a different prompt than the teacher saw, extracts the numbers from free text with a second pass of the model, and samples with Qwen's default top-p and top-k, which probably explains why its effects are much smaller than Erell's.

Zung also compared the tokens favored by a middle layer of the prompted teacher while it writes numbers with those favored by the student's middle layer when it answers the preference question, and found no clear relation. Schrodi et al. report that the signal is carried mainly by early layers (layers 0 and 7 in Qwen), which fits this null result.

### Ege: Gemma-3-4B on a laptop (MLX, bf16)

Before we had GPU access, Ege ran a reproduction attempt on Gemma-3-4B-it with a prompted wolf teacher, following the Cloud et al. prompts and filter. Neither a 3,000-example nor a 10,000-example student showed any transfer; the student named wolf less often than the base model. This was a single seed, and the matching control student was never run.

| Model | Says wolf |
|---|---|
| Base model | 5.1% |
| Prompted teacher | 70.6% |
| Student, 3,000 examples | 1.7% |
| Student, 10,000 examples | 3.1% |

Ege also trained fine-tuned wolf teachers at ranks 4, 16 and 64 on 400 question-and-answer pairs written by the prompted teacher. The teachers learned the preference, naming wolf in 87%, 92% and 56% of answers without any system prompt, but they also copied the prompted teacher's effusive style and mostly stopped answering the number task with numbers: only 5%, 0.2% and 0% of their number completions were valid lists. The code and data for these pilots are kept locally by Ege and are summarized in `pilots/ege_gemma_mlx/`.

### Zung: overfitting and transfer (penguin, own pipeline)

Zung trained students of a prompted penguin teacher at learning rate 2e-4 for many epochs and evaluated every epoch (`pilots/zung_investigate_loss_vs_sl_strength/`, figure `figures/zung_epochs_penguin.png` made by `analysis/zung_epochs.py`). A rank-4 student keeps gaining penguin answers, from 0.7% after one epoch to 12.1% after eleven, although its held-out loss rises from epoch 3 on. A rank-64 student peaks at 9.1% after three epochs and falls to 4.5% by epoch 7 as its training loss approaches zero. The base model names a penguin in 0.8% of answers in this setup. One seed, and a pipeline that differs from the reference one.

## How our results relate to earlier work

Nief et al. report only the rate of the target animal. In their sweep over 21 animals on Qwen, about half show a clear inverted U with student rank, but the peak varies from rank 8 for cat to 128 for eagle and phoenix; around six show no effect, a few animals the base model already likes, such as dog and elephant, appear to fall below their baseline at low rank, and panda falls steadily as rank grows. These values are read off their figures and are approximate. Schrodi et al. (Figure 2a) report larger jumps on Qwen for some animals, for example penguin from about 1–2% to 35–50% and panda from about 19% to 82%, but their students train for 10 epochs instead of 3, and they note that eagle, owl and panda transfer weakly in their setup because Qwen students often answer with their own name. Feng shows that much of this rank dependence disappears when the learning rate is tuned for each rank, which our learning-rate sweep confirms for weight-finetuned teachers.
