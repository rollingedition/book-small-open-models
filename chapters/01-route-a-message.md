---
chapter_id: route-a-message
---

# Build a router for the bank's inbox that hands off when unsure

By the end of this chapter, you can build a router that returns a team, a confidence and a hand-off flag for one message, score it on a fixed sample by three measures, and see why an untrained small model, prompted as it stands, can't be the router's first version.

In this book, the inbox is the single support queue where all of a bank's customer messages arrive before they're sent to the right team. Sending them on is a router's job. A router is the part of a system that looks at each input, such as a message or a document, and sends it to one of several handlers: a model, a processing pipeline, a team or a person. This book's router sends each message in the inbox to one of {{out:count-the-splits:labels}} teams. It is the whole system: a model, a prompt, a threshold and the code that sends a message on.

A router that picks a team for every message will sometimes pick the wrong one. A wrong team costs the customer time, and it costs support staff a step to pass the message on. This chapter builds a router that says when it is unsure.

In this book, a team is one of the fixed labels that a customer's message can be given, such as `card_arrival`. It names where the message is sent, not the people who read it. Support staff, in this book, are the people at the bank who read customer messages: those sent to a team, and those the router passes to a person because it can't send them on.

The messages and their teams come from a dataset that anyone can download. BANKING77 is a public dataset of about 13,000 customer questions to a bank, each labelled with one of 77 intents, such as reporting a lost card. It's used to train and test models that work out what a message is about. It is published under [CC BY 4.0](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE). What BANKING77 calls an intent, this book calls a team from here on, and the labels are written as they appear in the dataset.

This chapter builds a rough first version. In this book, a rough router is an early version of the program that sends each message to a team, one whose confidence cut-off is a placeholder or whose model is a stand-in. Both are true of this one. It is still a working router, because it returns an answer for every message and can be scored on every output.

You need Python and one call to a hosted model's API, which you may already have written. This chapter does not ask you to know how a transformer works inside. Where an internal matters, it gets one sentence.

Two shared pieces come first. The first is a recording of a stand-in model's answers to the test messages, which [the section on asking a model](#ask-a-model-for-one-team) introduces. Most examples read those answers offline, and one runs a small model live, in [the section that shows its failure](#show-what-a-small-model-does-first). The second is `router_lib`, a shared module in the book's `examples` folder. It holds the team labels, the router prompt, the hand-off rule and the measures. Every example imports it, so a function means the same thing in every chapter.

## What the router returns {#what-the-router-returns}

For one message, the router returns three things: a team, a confidence and a hand-off flag. The team is one of the labels, written as the label itself.

The confidence goes with the team. Confidence is a number from zero to one that says how sure a model is of its answer, often the probability it gives to that answer. It isn't always the real chance of being right, which has to be checked on labelled examples. The router's answer is the team, so its confidence says how sure it is of that team.

The flag then settles who takes the message. A hand-off flag is a yes-or-no value that an automated system returns with each answer. It is true when the system's confidence is too low to act alone, and the case then goes to a person instead. Acting alone, here, means sending the message on to its team.

In this chapter, the confidence has a narrow meaning. It is the probability llama-cpp-python returns for the constrained answer, and the recording keeps it as a log-probability. In plain terms, it is how much probability the model gives the team it wrote, and the model writes a team's name in tokens. A token is the unit of text a language model reads and writes: a word, part of a word or a punctuation mark, as cut by the model's [tokenizer](#measure-what-one-message-costs). Model limits and prices are counted in tokens. In formula form, confidence = exp(sum of log p(token)), the product of the probabilities of the answer's tokens.

This confidence is not a [softmax](#a-head-that-scores-the-teams) over the teams, which chapter 5 uses. It is a score, not a calibrated probability, and nothing in this chapter shows that a confidence of a given size matches how often the team is right. Chapter 5 checks that on the dev split. A dev split, or validation split, is the part of a dataset used to compare versions and choose settings while a system is being built. It's kept apart from the training data and from the test split, which gives the final score. Here it is a set of messages held back from the training file ([chapter 2](measure-the-routing-task#dev-test-and-fixed-samples)). The calibration check groups those messages into confidence bands and prints each band's count and accuracy.

| Output | What it is | What uses it |
| --- | --- | --- |
| Team | One label from the banking set | The destination the message is sent to, when the flag is false |
| Confidence | The probability llama-cpp-python returns for the constrained answer, as a score | The hand-off rule |
| Hand-off flag | True when the confidence is below the threshold | The person who takes the message |

The flag matters most, and the reason is operational. A router that always returns a team sends every message somewhere, including the messages it has no basis to route. A hand-off is the point where an automated system passes a case to a person instead of deciding it, usually because its confidence is low or the case is outside its scope. The person can route the message, and a router that says when it is unsure makes that person's work visible. We recommend that every router return the flag in every answer, true or false, so that each measure in the sections below can be computed from the output alone.

The research literature has a name for letting a router say when it is unsure. Selective classification, also called the reject option, is classification in which the model may decline to answer when it isn't confident, so that those cases can go to a person or a stronger model. It answers fewer cases, with the aim of making fewer mistakes on the ones it does answer. [Geifman and El-Yaniv's 2017 preprint on deep networks](https://arxiv.org/abs/1705.08500) describes the trade: the techniques can potentially and significantly improve a deep network's predictions on the inputs it keeps, by giving up coverage, the share of inputs that get an answer. Their method also lets a user set a target level of risk. The hand-off rule in this book does not do that. It picks a threshold on held-out data, and it gives no guarantee about the risk that remains.

The measurements in this chapter return teams only to be scored. The one-message example, in [the hand-off section](#hand-off-the-unsure-messages), returns a team only when the flag is false.

**Working rule:** Return the flag with every team, and send a message to a person whenever the flag is true. Return the team to the caller only when the flag is false. Keep the flag even when removing it would make a router look more complete, because the hand-off measure counts it.

## Ask a model for one team {#ask-a-model-for-one-team}

The router's team comes from a model, and the model is steered by a prompt. The prompt is the part of the router that the bank changes most often, so we fix it in one place. `router_prompt` builds one prompt for one message. The prompt asks for one team and gives the model the name of every team, the message, and the word `Team:` at the end, for the model to complete. It holds the team names and the one message being routed, and nothing else, so no other message from the sample reaches the model with it.

Every live and recorded run uses the same prompt text, from `router_lib.router_prompt`, so the words are the same in every run. What the model reads is not always the same. The recording wraps those words in the stand-in's chat template, and the live run in [the section on a small model](#show-what-a-small-model-does-first) gives the small model the raw text, without a template. A changed prompt is a different recording, so its scores can't be compared with the old ones. A prompt is part of the router's version, and a reader who changes it should record the change, the same way the book records a change of model.

The bank is the only name this book uses for the organisation. The bank's own router is a hosted model that it calls for each message. We have no access to one, and this book never calls a hosted model. In its place we use the stand-in, Qwen3-4B-Instruct-2507, a larger open model, and every router in the book is measured against the stand-in's answers. A reader's own hosted model will answer some messages differently, and score differently for that reason.

We chose the stand-in because anyone can reproduce its answers. Its licence is Apache-2.0, as [the model card of the GGUF repository](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/raw/a06e946bb6b655725eafa393f4a9745d460374c9/README.md) declares for the file at the revision this book pins. The file is `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, a quantized build that the llama-cpp-python library runs on a CPU. Its recording manifest names the file's SHA-256, so a reader who downloads the file can check it before anything runs.

The messages that the stand-in answers are fixed too. In this book, `test_1001` is a fixed sample of 1,001 messages from the test set, the same ones each time it is used. The stand-in answered every message in it once, and `test_40` is its first 40 messages.

The recording used greedy decoding and a fixed seed. Greedy decoding is a way of generating text from a language model: at each step it takes the single most likely next token instead of sampling. On one machine, the same prompt then nearly always gives the same output, at the cost of variety. [Chapter 4](prompt-and-constrain#ties-and-determinism) says how far that repeatability goes. The recording also used a grammar that allowed only the team names, so every recorded answer is one of the {{out:count-the-splits:labels}} labels. That grammar is why the recorded answers are always team names. Chapter 4 explains it, since it is the same idea that fixes the failure in [the section on a small model](#show-what-a-small-model-does-first).

A reader who has a model of their own can record its answers the same way. You write one function, `call_model`. It takes one message and returns the team and the answer log-probability, the same two things that the stand-in's recording stores. An answer log-probability is the logarithm of the probability that a language model gives its whole answer: the sum of the log-probabilities of the answer's tokens. It is never above zero, and the closer to zero, the more probable the model found the answer. The function `record_answers` calls `call_model` for every message in the sample, writes one line per message in the stand-in's format, and raises an error if the function returns a name that is not one of the teams. Everything else is the same for every model, so two recordings on the same sample can be compared line by line.

[Example: record-your-own-answers](../examples/record-your-own-answers.py)

Before you trust your own recording, check `record_answers` on the stand-in's answers. Here the stand-in function replays the recording, so the check tests `record_answers` and not a model. Every line it writes matches the recording, all {{out:record-your-own-answers:messages written}} of them. When you swap that function for a call to your own model, the same check shows whether your recording has the same shape as the stand-in's.

**Working rule:** Score every model on the same fixed sample, and record its answers with `record_answers` before you compare it with the stand-in. Say which sample each score is on, and set two scores side by side only when their samples match.

## Hand off the unsure messages {#hand-off-the-unsure-messages}

[The stand-in](#ask-a-model-for-one-team)'s answers give each message a confidence, and this section turns that confidence into the hand-off flag.

A hand-off rule is a condition for passing a case from an automated system to a person, for example that the model's confidence is below a set threshold. This book's rule is that one comparison. `handoff(confidence, threshold)` returns true when the confidence is below the threshold, and false when it is equal to the threshold or above it. A message that is handed off goes to a person. A message that is not handed off goes to the team the router named. Every route in this book that returns a team to a caller uses this function, so no caller can receive a team without the decision having been made.

The rule is simple to read, and the work is in choosing the number. In this book, a placeholder threshold is a confidence cut-off picked only so that the code can run, before data is used to choose a proper one. This chapter's is {{out:route-recorded-answers:placeholder threshold}}. No rule is behind that number, and every output that uses it says so.

Chapter 5 chooses the threshold on the dev split, by a rule stated there. It records the chosen value in the [adapter](#adapters-train-a-small-part-of-the-model)'s manifest, so a reader can see which threshold a result used and what it was chosen on. The test sample is never used to choose it. Until then, the placeholder is the only threshold this chapter has, and its results are for teaching the measures, not for judging the router.

The hand-off rate is the share of messages that go to a person, and it moves with the threshold. Raise the threshold and more messages go to people; lower it and more go straight to a team. The trade-off is the reason the choice is a measured one. Chapter 5 shows the trade-off on the dev split, at more than one setting, before it picks one.

[Example: route-one-message](../examples/route-one-message.py)

Follow one message through the whole route, from the recorded answer to a printed team. The example takes the first message of `test_40`, reads the stand-in's recorded answer for it, and routes it through `handoff` at the placeholder threshold. It prints the team, the confidence rounded to two places and whether the message was handed off, and it never prints the message's text. This message's confidence is {{out:route-one-message:confidence}}, which clears the placeholder, so the router keeps the message and returns its team, {{out:route-one-message:team}}. The script asserts that the message is not handed off. One message shows the shape of the output. It can't show how often the router is right.

**Working rule:** Choose the threshold on the dev split, never on the test sample, and report the hand-off rate beside accuracy every time. While the threshold is a placeholder, say so in each output, and keep its accuracy out of any claim about the router's result.

## Score the router on a fixed sample {#score-the-router-on-a-fixed-sample}

A router is scored on messages whose team is already known. In this book, `test_40` is a small fixed sample of messages from the test set, used for quick checks. It holds {{out:route-recorded-answers:messages}} messages. This chapter scores the router on it, so that every reader scores the same messages in the same order. [Chapter 2](measure-the-routing-task#dev-test-and-fixed-samples) explains how the samples were drawn, which split is used to choose settings, and why the test sample is kept out of that choice. The numbers below describe this sample only.

The router is measured by three numbers, and each one has its count beside it.

- **Accuracy** is the share of predictions that match the correct label: the number right divided by the number made. It can mislead when one class is much more common, because always predicting that class scores well. Here it is the messages whose team equals the gold label, divided by all the messages in the sample. A message that is handed off counts in the denominator, and it is wrong if its team is wrong.
- **Hand-off rate** is the share of cases that an automated system passes to a person instead of deciding itself, usually because its confidence is below a set threshold. Here it is the messages whose confidence is below the threshold, divided by all the messages.
- **Accuracy on messages not handed off** is the share that an automated system gets right among the messages it handles itself, leaving out those it passes to a person. It's also called selective accuracy. [Jones et al. (2021)](https://arxiv.org/abs/2010.14134) use that name in a study of [selective classification](#what-the-router-returns). Here it is the correct messages among those the router keeps, divided by the messages it keeps. It is reported as not defined when the router keeps none.

Each measure answers a different question. Accuracy asks how often the router is right overall. The hand-off rate asks how much of the work goes to people. The accuracy on kept messages asks whether the messages the router keeps can go straight to a team. Accuracy alone does not separate the two kinds of error. A wrong team that was handed off counts against accuracy, and so does a wrong team that reached a team unchecked. Only the third measure isolates the second kind, and that is the kind support staff feel directly.

[Example: route-recorded-answers](../examples/route-recorded-answers.py)

Here are the three measures on the sample, at [the placeholder threshold](#hand-off-the-unsure-messages). The example reads the recorded answers, applies the threshold to their confidences, and prints each measure with its count. The line to watch is the accuracy on messages not handed off, because it is the accuracy of the messages a team actually receives.

Read together, the three measures say that the placeholder does not protect the teams. The router is right on {{out:route-recorded-answers:accuracy}} of the sample, which no team should accept on its own. The threshold hands off only {{out:route-recorded-answers:handed off}} of the messages, so most of the sample reaches a team. Those kept messages are routed right at {{out:route-recorded-answers:accuracy on messages not handed off}}, only a little above the accuracy on the whole sample. A router that returns a team for every message is not yet one the bank can use.

A sample this small can show that a router fails, and it can show how the measures move. It cannot tell two routers apart with confidence. Chapter 2 sets out the larger samples, and chapter 5 measures its chosen threshold on the same kind of sample.

**Working rule:** Report accuracy, the hand-off rate and the accuracy on messages not handed off together, each with its count, on the same fixed sample, and compare two routers only when both were measured on that sample.

## Show what a small model does first {#show-what-a-small-model-does-first}

The obvious shortcut is to drop [the stand-in](#ask-a-model-for-one-team) and ask a small model directly. SmolLM2-135M-Instruct is a small open language model from Hugging Face with about 135 million parameters, trained to follow instructions. It's small enough to run and fine-tune on an ordinary computer, without a GPU. It is the smallest model in the family that this book keeps, and the core model for the rest of the book. It loads offline from its pinned revision. If it answered with a team name, the router would need no recording at all, so the shortcut is worth testing before anything else is built on it.

The test asks the model the same question the router would ask. The model gets the router prompt for the first 20 messages of the sample, with no constraint on its answer and a cap of a few tokens. Make a guess first: how many of those answers will be team names, with nothing holding the model to the list? Then count them.

[Example: unconstrained-first-try](../examples/unconstrained-first-try.py)

None of the model's answers is a team name, so the router has nothing to send to a team. The measurement keeps its answers and never returns them to a caller.

This failure does not show that a small model can never route. It shows that this model, asked this way, does not return a team. There are two different fixes, and we take them in order. Chapter 4 constrains the answer, so the model can only write a team name. Chapter 5 trains a head on the model, so each team gets a score from a single forward pass. This chapter does neither, which is why its router runs on the stand-in's recorded answers.

**Working rule:** Before a model routes anything, count its answers that are team names on a fixed sample, and compare the count with the sample's size. If the model does not return a team for every message, do not route with it as it stands. Constrain its answer to the teams, or train it for the task. A hand-off rule placed on an answer that is not a team protects a team that does not exist.

## Where a rough router breaks {#where-a-rough-router-breaks}

A rough router breaks in four ways in production, and each one leaves a sign that support staff can see.

The first is a team name that does not exist. A free-text model can write a team that is not on the list, or a sentence, and a router that sends that text on has sent the message to nobody. [The stand-in](#ask-a-model-for-one-team)'s recording cannot do this, because its grammar allows only the labels, but a reader's model can. The sign is an answer that is not a team name, and [the unconstrained test](#show-what-a-small-model-does-first) counts the answers that are team names. A router should treat such an answer as an error, count it, and send the message to a person. `record_answers` already raises an error for that case, and the router must do the same.

The second is drift. The stand-in's answers hold only for the file, the prompt and the sample they were recorded with. The recording's manifest names the file's SHA-256, the prompt's hash, the decoding and the sample, so a change to any one of them is a different recording. A reader who sees a score move with no change to the code should compare the manifest first, and then the prompt.

The third is a threshold that stops fitting. A threshold chosen on one dev split can stop fitting when the mix of messages changes. The sign is a shift in the hand-off rate, or in accuracy on the messages kept, when the router is measured on new dev messages. Chapter 5 records the threshold with the dev split it was chosen on, so the bank can see what the number was fitted to, and [chapter 9](version-watch-and-fall-back#watch-the-hand-off-rate) watches for the shift.

The fourth is cost and the load on people. A hosted model bills each call. A router that the bank runs bills in compute on its own machine, and [chapter 3](choose-a-base-model#measure-what-one-message-costs) counts what one message costs in tokens and forward passes, while [chapter 10](when-a-small-model-is-the-wrong-choice#count-the-bill-and-the-machine) turns a recorded speed into a bill. Each hand-off is work for a person, and the hand-off rate is the share of that work. We recommend putting the hand-off rate on every report about the router, beside accuracy, so the cost of the flag is never left out.

A router that cannot say when it is unsure hides its mistakes, and the flag makes them countable. The chapter made these decisions. Later chapters keep them, or change them and say why:

- The router returns a team, a confidence and a hand-off flag, and every route that returns a team goes through `handoff`.
- The threshold is a placeholder until chapter 5 chooses it on the dev split.
- Every router is scored by accuracy, the hand-off rate and accuracy on messages not handed off, on the same fixed sample, with counts beside each.
- The stand-in is the baseline, and its answers are recorded. A reader's own model records its answers the same way, with `record_answers`.
- A model that does not return a team for every message is not yet a router.
