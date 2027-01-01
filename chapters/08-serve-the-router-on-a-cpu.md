---
chapter_id: serve-the-router-on-a-cpu
---

# Serve the router on a CPU, with the hand-off inside the route

By the end of this chapter, you can serve the router as one `POST /route` endpoint that returns a team, a confidence and a hand-off flag for each message. You can also test that the route never returns a team for a message it has handed off.

The route is where the hand-off rule either holds or fails. [Chapter 1](route-a-message) set out the teams, and [chapter 5](fine-tune-with-lora) built a head that gives a team and a confidence in one forward pass, and it chose the threshold that decides when a message goes to a person. This chapter puts that model behind an HTTP route, which is where the inbox's software sends a message and reads back a team or a hand-off.

If a caller can get a team from the route for a message the router has flagged, the flag does nothing, however carefully chapter 5 chose its threshold. So the route computes the flag itself, from the same answer as the team, and it returns a team only when the flag is false. Nothing else in the chapter is as important as that rule.

This chapter serves the float32 adapter that [chapter 5](fine-tune-with-lora#use-the-recorded-adapter) took from the recording as it was. [Chapter 7](quantize-and-measure) makes a weight-only int8 copy, `banking77-lora-v1-int8`, and measures the copy. This chapter does not. It also measures nothing about speed. That comparison comes from a recording in [chapter 10](when-a-small-model-is-the-wrong-choice), and nothing in this chapter predicts it.

## One route that returns the hand-off {#one-route-that-returns-the-hand-off}

A route, in a web application, is the rule that ties an HTTP method and path, such as `POST /route`, to the function that answers it. The web framework matches each request to a route, runs its function and sends back the result. The framework here is FastAPI, pinned at {{version:fastapi}} in `examples/requirements.txt`. The router has one route, `POST /route`. A caller sends a JSON object with one field, `message`, which holds the text of one inbox message. The route answers with a JSON object of five fields: `team`, `confidence`, `handed_off`, `adapter` and `version`.

Each field has one source, and that matters for the hand-off. The `confidence` is the softmax probability of the team the model chose, which is the meaning [chapter 5 gave it](fine-tune-with-lora#a-head-that-scores-the-teams). The `handed_off` flag is the result of `handoff(confidence, threshold)`, which is true when the confidence is below the threshold. The comparison is written as `not confidence >= threshold`, so a confidence that is not a number, NaN included, is handed off too. The threshold is not typed into the route. The route reads it from the adapter's manifest, where chapter 5 wrote the value it chose on the dev split, so the route and the chapter cannot disagree about the number. The `team` is `None` when `handed_off` is true, and it is the team's label otherwise. The `adapter` and `version` fields tell the caller which model answered. The manifest has no field for the adapter's version, so the version is the suffix of the adapter's name: `banking77-lora-v1` reports `v1`.

The route calls the classifier once per request. One forward pass gives the team and the confidence together, and the flag is computed from that same confidence. The two cannot come from two different calls and drift apart. A reader who opens the module will find one route of its own, and one path to a team, the answer the route builds after the flag is set. FastAPI adds its documentation pages, which return no team. We recommend that a router keep this shape: one route, one model call, one flag, and the team read only after the flag. A second route that skips the flag would be the quickest way to undo the work of chapter 5, and it would be hard to notice, because it would still return correct teams for the messages it does not hand off.

Each message of `test_40`, a [fixed sample](measure-the-routing-task#dev-test-and-fixed-samples) of 40 that the book uses for quick checks, goes to the route, and the test counts the flags and the teams. It prints counts and never the text of a message.

[Example: serve-route-testclient](../examples/serve-route-testclient.py)

The flag and the team agree in this sample. The route answered every request, and the hand-off count is {{out:serve-route-testclient:handed off}}. Every flagged message came back without a team: {{out:serve-route-testclient:handed off, team is None}}. Of the messages the route kept, {{out:serve-route-testclient:not handed off, team is the gold label}} have the labelled team, the gold label this book scores against. That kept count is the measure [chapter 2](measure-the-routing-task#three-measures-each-with-its-denominator) calls accuracy on the messages not handed off: the correct messages among those the route did not flag. A handed-off message has no team to score, so it stays out of that count. The last count checks the label set: the number of team names outside the list is {{out:serve-route-testclient:team names outside the list}}.

The output shows the rule's shape: a flagged message has no team, and a kept message has one. That holds for the 40 messages of the sample, which is evidence, not a proof about every request. The proof is in the code. The route test checks that the code does what the rule says, on a sample the reader can rerun.

**Working rule:** Compute the flag in the route, from the same confidence as the team, with `handoff`, and return a team only when the flag is false. Do not add a second route, a field or an option that returns a team for a message the flag has marked. If a caller needs a team for every message, the answer is a person for the messages the flag marks, not a team from the route.

## Load the model once at startup {#load-the-model-once-at-startup}

A route that loaded the model for each request would repeat the same work on every message. The route in this chapter does not, and the reason is where the code sits. Before it loads anything, the function `make_app` checks the adapter's files against its manifest, and it checks the base model's revision against the pin that the manifest records. It raises an error and builds no app on any mismatch. The check is [chapter 9](version-watch-and-fall-back#check-the-adapters-files-against-its-manifest)'s, and this chapter relies on it. After the check, `make_app` reads the manifest, then loads the tokenizer and the model with `load_classifier`, and only then does it define the route. The route function itself only calls `classify` and then `handoff`. So the model is loaded when the app is built, and each request uses the model that is already in memory.

The route test builds the app once and sends all 40 messages to that one app, so the 40 requests share one load. Loading is part of building the app, not a step a caller takes, and a caller cannot make the route load a second copy by sending a request.

Threads are the other setting that belongs at startup. `make_app` takes the thread count as its `threads` argument, which defaults to two, and it calls `torch.set_num_threads` with that count before it loads the model. So every process that builds the app sets its threads before the first model call. The PyTorch documentation says the call sets the intra-op thread count on the CPU, and that "set_num_threads must be called before running eager, JIT or autograd code" if the count is to hold ([torch {{version:torch}} documentation](https://docs.pytorch.org/docs/2.16/generated/torch.set_num_threads.html)).

Intra-op threads are the CPU threads that share the work inside a single operation, such as one large matrix multiplication. PyTorch sets their number separately from inter-op threads, which run different operations at the same time. The `set_num_threads` setting covers only the first kind. Two threads is the book's choice, not a measured best. The book's examples have a budget of two vCPUs, so the book sets two threads for them, and a reader on a different machine should choose a count and measure it. The choice is labelled as the book's, because no output in this chapter compares one thread count with another.

**Working rule:** Build the app once per process, with the thread count that process should use, and before the first request. On a two-vCPU budget, as this book uses, keep the default of two threads, and choose another count only after you have measured your own machine with your own messages.

## Know what the route cannot score {#reject-what-the-route-cannot-score}

Two kinds of request cannot be scored, and the route handles them differently. The first is a request that lacks the field the route needs. The route declares its body as a model with one required field, `message`. A body without that field gets status {{out:serve-route-testclient:status on an empty body}}. The route test ends by sending such a body, and the reply's `detail` field is a list, which the test asserts. A caller that receives a 422 has no answer to read, and it should not look for a team in that body.

The second kind of request is a message too long to read in full. The model reads a message as tokens, which are pieces of text, and a long message has more of them. Truncation is cutting a text to a maximum number of tokens before a model reads it. It keeps every input within a set limit, but whatever is cut off has no effect on the answer, even if it mattered. The function `classify` calls the tokenizer with truncation on and `max_length` set to 128, so a message longer than 128 tokens is cut at 128. The route does not check the length, and its answer does not say that a cut happened. The same 128 was used in training: the script that recorded `banking77-lora-v1`, `recordings/lora_full.py`, trains with `max_length` set to 128. So the cut at serving is the cut the model was trained with, and that is the reason the route uses it.

A shorter cut, at 64 tokens, is a common choice, and the count below shows what it would touch on the test sample of 200 messages, the sample that [chapter 5](fine-tune-with-lora) compared models on. The example prints how many of the 200 messages are longer than each cut. Only the tokenizer loads here, and no model runs.

[Example: truncation-count](../examples/truncation-count.py)

On this sample, a cut at 64 tokens would touch {{out:truncation-count:messages over 64 tokens}} messages, and the cut at 128 tokens, the one `classify` applies, would touch {{out:truncation-count:messages over 128 tokens where classify() cuts}}. Like the route test, this is one sample. It does not say how often long messages occur in a different inbox, and that rate has to be counted on the reader's own messages.

The example's second half shows what the cut does to a message that is long. It repeats the text of the first `test_200` message until the text is longer than 128 tokens, then tokenizes it with the settings `classify` uses. The message reaches the model as {{out:truncation-count:repeated message tokens after the cut}} tokens, down from {{out:truncation-count:repeated message tokens before the cut}}. The tokenizer's truncation side is {{out:truncation-count:truncation side}}, so the cut drops the end of the text and keeps its start.

A reader whose messages run longer than this sample has to count them before serving, and the route will not count them for the reader. The route does not reject a long message. It cuts the message, scores what is left, and returns a team when the flag is false, and nothing in the answer shows that a cut happened. So the check belongs before the route, in the caller's hands. We recommend treating a message the route would cut as a message for a person, outside the route, and not as a message to guess. A guessed team would look like a routed message and carry no flag, so no one would know to check it. A message the cut touches is scored on its beginning only, and the caller is not told. That is a quiet failure, and the reader should decide what happens to such messages before the route takes them. The safe outcome, which this book recommends, is that a long message goes to a person, outside the route, with the count reported beside the rest of the results.

**Working rule:** Count the messages longer than the cut before you serve a set of messages, with the tokenizer of the adapter's base model and the same cut the route uses. The route cuts a longer message at 128 tokens and scores only what is left, so when the count is above zero, send those messages to a person outside the route, and report the count with the hand-off rate.

## Test the route in the same process {#test-the-route-without-a-socket}

The route's rule, a team only when the flag is false, has to be checked on real answers, and FastAPI's test client lets a test do that without starting a server. The FastAPI testing tutorial says that its test client is used like `httpx`, and that calls to it are ordinary calls, with no `await` ([FastAPI {{version:fastapi}} testing tutorial](https://raw.githubusercontent.com/fastapi/fastapi/0.170.1/docs/en/docs/tutorial/testing.md)). So a test is an ordinary Python loop, and each call returns an answer it can read.

The route test uses that client. It builds the route from the recorded folder, sends it each of the 40 messages of `test_40`, and reads back the JSON of every answer. It does not start uvicorn, and it does not print message text. Every answer came back with status 200, and the test prints the keys of the first answer, which are the five fields listed in [the first section](#one-route-that-returns-the-hand-off). The counts it prints are the ones the route's rule predicts: the handed-off count, the flagged messages with no team, the kept messages with the gold team, and the team names outside the list. It also sends a body with no `message`, prints that reply's status, and asserts that its `detail` field is a list.

The test does not start a server, and that is a choice. A server started inside a test would need a free port, a wait for start-up and a clean shutdown, and each of those can fail for reasons that have nothing to do with the hand-off rule. A reader who wants a check against a running server can send the same 40 messages to that server and compare its counts with these. The output is the same on every run, because `setup_runtime`, which the test calls before it builds the route, fixes the seeds, requires deterministic algorithms and sets the default type to float32. A reader who runs the test again and gets different counts has found a change in the model, the data or the environment, and should stop and find out which before trusting the route.

Flag and team are checked together, for every answer in the sample: a flagged answer has no team, and a kept answer has one. A test that checked only the status code would pass a route that returned a team for every message, and it would miss the flag altogether. So the test prints both counts.

**Working rule:** Test the route through the test client on a committed sample, and print the counts that tie the flag to the team: the number of handed-off messages, the number of those with no team, and the number of team names outside the list. A test that checks only the status code does not show that the hand-off rule holds. Each claim the test makes should have a printed line behind it, because a line is what the book can quote and a reader can rerun. A claim without a line is a claim the reader has to take on trust.

## What goes wrong in production {#what-goes-wrong-in-production}

A route that passes its test can still fail once it runs under a server, and the test does not show these failures. The test runs once, on a committed sample, with the code as it stands. Production runs for as long as the service does, on messages nobody has sampled, and often under more than one process. Each of the failures below is a way the sample can be right while the service is wrong.

The first is the copies of the model. The deployment page for uvicorn, the server this chapter's route is meant to run under, says that "Unlike gunicorn, uvicorn does not use pre-fork, but uses spawn" ([uvicorn {{version:uvicorn}} deployment guide](https://raw.githubusercontent.com/encode/uvicorn/0.58.0/docs/deployment/index.md)). A spawned worker is a helper process that starts as a fresh Python interpreter rather than a copy of its parent. It doesn't get what the parent already holds in memory, so it has to import its modules and load its data again. The module below builds the app when uvicorn imports it, so each worker that imports it loads its own copy of the model. We read the spawn quote as meaning that, and the chapter does not measure the memory a copy costs. A reader should count the copies: the number of worker processes, times the model's footprint on their own machine, before choosing how many workers to run.

Run from the examples folder, where `router_lib` and `data` are, the module that uvicorn imports is one line of setup and one line of app:

```python
# serve_route.py
import router_lib

app = router_lib.make_app("data/recorded/lora-full", threads=2)
```

The command is `uvicorn serve_route:app`. uvicorn takes its application as `"<module>:<attribute>"`, and its [settings page at the same tag](https://raw.githubusercontent.com/encode/uvicorn/0.58.0/docs/settings.md) gives `APP` in that form.

The second is a conflict between two options. The same page says, "The `--reload` and `--workers` arguments are mutually exclusive." A reader who develops with automatic reloading cannot run several workers in the same command. A reader who runs several workers is running without reload, so a change to the code needs a restart. Both facts come from the server's own page, and both should be in the reader's runbook.

The third is threads. Each worker process sets the thread count its `make_app` call asks for, so the total number of threads grows with the number of workers. On the two vCPUs this book budgets for, two threads per worker means one worker. We recommend that a reader count the total threads before adding a worker, and keep the total at or below the cores the machine has. That is a rule of thumb. This chapter does not measure what happens when the total goes above the core count, and it does not claim a number for it.

The fourth is the hand-off rate. The flag depends on the threshold that chapter 5 chose on the dev split, and on the messages the inbox sends. The route returns the flag on every answer, so the rate of flagged messages can be counted from the route's own output. If the rate moves, the route cannot say why. Its answers do not show whether the inbox's messages changed, whether the model changed, or whether the threshold was edited. [Chapter 9](version-watch-and-fall-back) watches this rate, and it adds versions and a fallback to people.

The fifth is the long messages, which [the section on what the route cannot score](#reject-what-the-route-cannot-score) covers. The cut at 128 tokens does not announce itself, so the count above has to be taken again on the messages the route actually receives.

The sixth is the lack of a record. A route that returns the flag but logs only the status code cannot show, after a change, how the hand-off rate moved, or which model gave an answer. An adapter version is the identifier of one trained release of an adapter, the small set of weights that fine-tuning adds to a base model. Recording it with each prediction shows which weights produced the result. We recommend that each answer be logged with its flag, its adapter and its version, so that the rate can be counted from the logs as well as from the test.

What the chapter settled:

- The route returns the flag in every answer, and a team only when the flag is false.
- The route serves `banking77-lora-v1` in float32, with the threshold read from its manifest.
- Before it loads the model, `make_app` checks the adapter's files and its base pin against the manifest, and it builds no app on a mismatch ([chapter 9](version-watch-and-fall-back#check-the-adapters-files-against-its-manifest)).
- The route cuts each message at 128 tokens, the length the model was trained with.
- Each worker process holds one model and builds it with two threads, the book's choice for a two-vCPU budget.
- The version the route reports is the suffix of the adapter's name.

The hand-off holds or fails in the route, so the route computes the flag.

**Working rule:** Run one model per worker process, built with the thread count you have measured for your machine. Keep two threads per worker, as this book does, until your own measurement says otherwise. Count the worker processes before you count the model's memory on the machine, and keep `--reload` and `--workers` apart. Watch the hand-off rate the route returns, beside its errors, from the first day the route serves messages.
