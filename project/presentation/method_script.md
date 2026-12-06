# Method presentation — Muquan Yu

Target: approximately 3 minutes (around 400 spoken words; allow brief pauses for the examples). Slide numbers refer to the initial eight-frame deck; use the titles after the other presenters insert their slides.

## Slide 3 — A minimal task for compositional generalization (35–40 s)

To study compositional generalization, we design a simple string manipulation task. The model receives an input string and two operations, and needs to execute them in the specified order. We use three primitives: reverse, rotate left, and swap the first two characters. For example, reversing ABCDE gives EDCBA, and swapping its first two characters then gives DECBA. The key design choice is that all three operations are permutations. They preserve both the length and the characters of the string, so composing operations does not introduce unfamiliar symbols.

## Slide 4 — Isolating unseen operation orders (40–45 s)

Next, we separate the six ordered pairs of distinct operations into four training compositions and two held-out compositions, as shown in the table. Every primitive appears individually in training and also in both operation positions. So the model has seen all the individual skills, but not the two held-out orders. We also use disjoint input strings across splits, match the length distributions, and remove examples where skipping an operation or reversing the order could produce the correct answer. This makes the test specifically about combining familiar operations in new orders.

## Slide 5 — Three matched supervision schemes (45–50 s)

We then fine-tune the same Qwen model under three supervision schemes. Direct predicts only the final answer. Steps predicts the correct intermediate state first, followed by the final answer. Copy Control instead reproduces the original input before predicting the final answer. The copy condition is important because Steps has longer training targets than Direct. Copy provides roughly the same amount of extra output text, but no intermediate execution result. All three models use the same training data, LoRA configuration, optimizer, and training budget. The main difference is therefore what information the model is trained to generate before its final answer.

## Slide 6 — Does the model use its intermediate state? (45–50 s)

Finally, better accuracy alone does not tell us whether the model actually uses the intermediate state. To test this, we prefill the assistant response with either a correct or a modified first step. Here, we swap the last two characters of the intermediate state without changing the original prompt. If the model continues from that modified state, the final answer should also change in a predictable way. We measure both how often the answer changes and how often it correctly follows the supplied state. We also examine first-step and continuation errors separately. With this design, we can investigate not only whether intermediate supervision helps, but also how the generated state influences the final output. Now let's move to the experimental results.
