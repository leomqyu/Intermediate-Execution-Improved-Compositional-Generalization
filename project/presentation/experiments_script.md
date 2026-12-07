# Experiments & Conclusion presentation — Wei Dai

Target: approximately 3 to 3.5 minutes (around 450 spoken words; allow brief pauses for the tables). Slide titles match `presentation.tex`; hand off smoothly from Muquan Yu's closing line (*"Now let's move to the experimental results."*).

## Slide — Steps reaches 85% on held-out compositions (40–45 s)

Thank you. Let's turn to the experimental results on 400 seen and 400 held-out test examples.

All three models learn the training compositions well: Direct reaches 84.2%, Copy Control reaches 79.0%, and Steps reaches 88.5%.

The contrast appears immediately on the held-out operation orders. Both Direct and Copy collapse to 0.2%—essentially zero. In contrast, Steps reaches 85.0%, a gain of 84.8 percentage points over both Direct and Copy, with 95% paired bootstrap intervals well above 81 points.

One quick methodological note: each model was trained with a single random seed, so these intervals reflect variation across test examples rather than training-seed variance. Even so, the gap between 0.2% and 85% is unmistakable.

## Slide — The gain holds for both unseen orders (40–45 s)

Next, we check whether this gain is driven by a single held-out order or simply by longer outputs.

Steps performs strongly on both unseen compositions: 86.5% on *swap first two, then reverse*, and 83.5% on *rotate left, then swap first two*. Direct and Copy stay at 0% and 0.5% on those exact pairs.

The Copy control rules out a length-only explanation. Copy and Steps have very similar average target lengths—11.24 versus 11.96 tokens—and all three models trained in nearly identical time, about 545 seconds on an L40S. Yet Copy solves at most one example per held-out order.

Finally, look at the single-operation primitives at the bottom. Direct already scores 76% on individual operations, so it knows the primitives reasonably well; its bottleneck is composing them in unseen orders. Supervising the first step also boosts primitive accuracy for Steps to 94.7%.

## Slide — Where do the 60 wrong answers come from? (40–45 s)

Even at 85% accuracy, Steps still gets 60 out of 400 held-out examples wrong. Where do those errors come from?

This table splits the 400 predictions by whether the generated first step was right or wrong. First, there are zero parsing failures. Second, the 60 errors split almost evenly: 32 are continuation errors after a correct first step, and 28 are first-step errors. Neither failure mode dominates.

Overall, Steps predicts the first step correctly 92.5% of the time, and given a right first step, it finishes correctly 91.4% of the time. Across all 400 examples—including cases where step one was wrong—91.0% of final answers match the second operation applied to the model's own predicted first step. That strongly hints the model is conditioning on what it writes.

## Slide — Steps follows 92 of 100 edits to its own first step (45–50 s)

To test that directly, we run the prefix intervention on 100 held-out examples by swapping the last two characters of the supplied intermediate state.

For Steps with an oracle state, accuracy is 94% before the edit. After the edit, 99% of answers change, and 92% match the new state-consistent continuation. We see the same pattern when we edit the model's own self-generated first step: 99% change and 92% follow the edit—and on the 96 cases where its self-generated step one was originally right, accuracy is 93.8% before the edit versus 92.7% after.

Removing the operation history in the state-only condition lowers accuracy to 72% and 67% because that prompt format is out of distribution, though the direction stays the same. Meanwhile, Direct and Copy frequently change their outputs when perturbed—88% and 78%—but almost never compute the right continuation, remaining at just 1% to 2%.

## Slide — Takeaways and limitations (25–30 s)

To wrap up: in this clean permutation setting, supervising intermediate execution states dramatically improves compositional generalization to unseen orders, and a target-length explanation does not hold. Both error analysis and prefix edits show that Steps reliably reads and continues from its intermediate state text.

We also want to be clear about scope: our study uses one 0.5B model, one training seed, and a synthetic two-step task, and textual perturbation establishes input–output sensitivity rather than an internal neural mechanism. Extending this to multiple seeds, larger models, deeper compositions, and representation-level probing is a natural next step.

Thank you for listening—we are happy to take any questions.

---

## Quick Q&A Cheat Sheet (not spoken unless asked)

- **Why did Self-generated go from 90% before edit to 92% after edit?**
  Before-edit (`self_control`) checks exact match against the *gold* final answer, so the 4/100 cases where the model's own step 1 was wrong are scored as incorrect (0/4). After-edit (`self_modified`) checks *state-consistent* continuation from the edited self-state, where the model still follows the edit on 3 of those 4 cases. On the 96/100 subset where self-step-1 matched gold, it is **93.8% before vs. 92.7% after**—completely consistent.
- **How can 2 cases have a wrong first step yet a correct final answer (Slide 3)?**
  On 2 of the 30 wrong-step-1 cases (`bfadec` and `bfecda` under `ROTATE_LEFT -> SWAP_FIRST_TWO`), the model made a minor tail-character typo in Step 1 but recovered the correct final string; on 26 of the remaining 28 cases, it faithfully applied operation 2 to its own wrong Step 1 (338 + 26 = 364 = 91.0% state-consistent).
- **Could Steps win just because its primitive accuracy is higher (94.7% vs. 76.0%)?**
  First-step supervision does improve primitives, so part of the gain comes from stronger primitive execution. However, Direct already achieves 76% on primitives yet scores 0.2% on held-out compositions, proving that its primary failure is compositional ordering.
- **Why did you switch from v1 to v2?**
  The v1 pilot included `APPEND_X`, so held-out `APPEND_X -> REVERSE` forced `REVERSE` to run on strings containing `x` (never seen in training), confounding unseen ordering with primitive input-domain shift. v2 uses pure permutations to isolate ordering cleanly.
