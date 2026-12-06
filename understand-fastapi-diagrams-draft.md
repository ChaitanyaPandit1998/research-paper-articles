# How I Traced a FastAPI Validation Error with Understand

I built Understand because I want to be able to explain the code I build with AI. When I’m reading a pull request, I can open the source behind an explanation and ask about the part I’m still working through.

![Tangled black lines resolve into clear paths with connected dots.](understand-fastapi-diagrams-assets/understand-concept.png)

*Understand turns complex material into a story you can follow, with links back to the source.*

I tried this on FastAPI PR #12199, opened by Sebastián Ramírez (`tiangolo`). The tutorial endpoint returned **HTTP 200** for `limit=100` and **HTTP 422** for `limit=101`. **Where does FastAPI decide that `101` is too high?** [FastAPI PR #12199](https://github.com/fastapi/fastapi/pull/12199)

> **Could you explain what changed in a pull request after its tests pass?** Geoffrey Litt, a design engineer at Notion, explores that question in his AI Engineer talk. He shows how agents can turn code changes into walkthroughs and quiz readers to help them spot gaps in their understanding. [Understanding is the new bottleneck](https://ai.engineer/talks/WkBPX-oDMnA-understanding-is-new-bottleneck) · [Watch the quiz segment at 10:05](https://www.youtube.com/watch?v=WkBPX-oDMnA&t=605s)

In the first article, I used Understand to unpack a short passage about the Riemann Hypothesis. This time, I’m applying the same habit of following an explanation back to its source to a real pull request. [Read the first article on Medium](https://medium.com/%40mohitchaitanya/i-built-an-ai-tool-for-reading-code-then-i-gave-it-the-riemann-hypothesis-33481a45f8b6)

**In this article**

Follow one FastAPI request in Understand. Use Direct mode to find the code that hands the query value to validation, use the Story diagram to predict what happens next, and check your prediction against a local test.

**Table of contents**

1. [Load the PR and ask a follow-up](#1-load-the-pr-and-ask-a-follow-up)
2. [Follow `101` in Direct mode](#2-follow-101-in-direct-mode)
3. [Follow the same request in Story mode](#3-follow-the-same-request-in-story-mode)
4. [Check what you can predict](#4-check-what-you-can-predict)

## 1. Load the PR and ask a follow-up

FastAPI PR #12199 lets developers group related query parameters, headers, or cookies into a Pydantic model, where they can define validation rules together. I’m focusing on one query parameter, `limit`. Using Understand, I’ll trace where FastAPI passes it to validation and check why `100` works while `101` returns HTTP 422.

I pasted the URL for FastAPI PR #12199 into Understand’s **Pull request** tab and clicked **Load PR**.

![Understand’s desktop Pull request tab showing the URL for FastAPI PR #12199 and the Load PR button.](understand-fastapi-diagrams-assets/pr-entry.png)

*Understand’s PR entry screen before import. [View the reading plan created after import](understand-fastapi-diagrams-assets/pr-setup.png).*

After the import, I opened **Implementation: fastapi - part 1** and clicked **Generate this chapter**. The Overview explained that FastAPI reads individual request values and validates them together as a Pydantic model. It also explained how OpenAPI lists the individual fields and flagged that some response-handling code fell outside the imported patch excerpts.

![Understand’s original FastAPI explanation with the Overview open, the chapter list visible, and the summary of grouped request parameters.](understand-fastapi-diagrams-assets/pr-initial-explanation.png)

*The first generated explanation describes the general flow and shows where the imported evidence ends.*

I wanted to see what that flow meant for one concrete request. I opened **Ask a follow-up** and asked Understand to trace `101` through validation and identify which parts needed evidence from the test or routing code.

![Understand’s Ask a follow-up panel showing the full submitted question about GET /items/?limit=101 and what the PR chapter can verify.](understand-fastapi-diagrams-assets/pr-submitted-question.png)

The tutorial uses Pydantic, a Python library that checks incoming values against the rules defined in a model. In the `FilterParams` model, `100` has two uses on the same line. [Tutorial model at the imported commit](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/docs_src/query_param_models/tutorial001_an_py310.py#L9-L18)

```python
limit: int = Field(100, gt=0, le=100)
```

- **The first `100` is the default.** FastAPI uses it when you leave `limit` out of the request.
- **`le=100` sets the maximum.** A supplied value can be at most `100`.

Here’s how Understand answered the question.

![Understand’s answer about limit=101, its note about what the imported chapter can establish, and its source citation buttons.](understand-fastapi-diagrams-assets/pr-answer-focused.png)

*Look at the last paragraph above the citation buttons. Understand identifies the handoff to validation in the chapter and explains what I’d need to check to confirm the HTTP response.*

## 2. Follow `101` in Direct mode

**Direct mode** explains the material step by step and lets you open the source behind its claims.

I opened **Validate the collected values as one model** in the PR chapter and clicked its citation. Understand opened the evidence panel at **chapter lines 126–149** and showed the corresponding lines in `fastapi/dependencies/utils.py`. [Query collection and validation in the pinned source](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/dependencies/utils.py#L763-L782)

- **Lines 763–765 read and store the value.** FastAPI reads `"101"` from the query string and stores that text under `limit` in `params_to_process`, the dictionary of collected values.
- **Lines 779–782 hand off the dictionary.** `value=params_to_process` shows what FastAPI passes to the model validation helper. The helper returns a value and any errors it found.

![Understand’s desktop citation panel showing the file path, original line numbers, GitHub link, and highlighted validation call.](understand-fastapi-diagrams-assets/pr-pinned-citation.png)

*Look for **780** in the **After** column. That’s the Python line where FastAPI passes the collected values to validation. **Open on GitHub** takes you to the file at the imported commit.*

### What did the client actually get back?

The follow-up answer points out that the `422` entry in the imported patch belongs to OpenAPI, the API description. It documents a possible response. I used a local test to see what the server actually returned for `limit=101`.

The model interprets `"101"` as the number `101` and applies `le=100`, the rule from Section 1. Validation fails, and FastAPI’s default validation error handler sends **HTTP 422**. [Default validation error handler](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/exception_handlers.py#L20-L26)

I ran the tutorial endpoint locally at the imported commit using FastAPI’s `TestClient`. `limit=100` returned **HTTP 200**. `limit=101` returned **HTTP 422** with one error. These fields identify the input and the rule it broke.

```json
{
  "type": "less_than_equal",
  "loc": ["query", "limit"],
  "input": "101",
  "ctx": {"le": 100}
}
```

The PR’s own test sends `150` with two other invalid inputs. It checks for **HTTP 422** and specifically for a `limit` error with the same maximum. The local run above checks the exact request from the opening. [PR test at the imported commit](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/tests/test_tutorial/test_query_param_models/test_tutorial001.py#L59-L78)

I wanted one diagram that showed the whole request. I opened a new study in Understand’s **Documentation** workspace and pasted a short summary of three things I’d checked.

- **The code** passes the collected query values to model validation.
- **The rule** caps `limit` at `100`.
- **The local test** returned HTTP 422 for `limit=101`.

Understand generated the Direct diagram below from that summary and displays it as an interactive map using React Flow. The Story view in the next section uses the same study. Citations in both views open the summary I pasted into Documentation. [Understand architecture guide](https://github.com/ChaitanyaPandit1998/code-understanding-tool/blob/a2c92761cfef75387091397256d769c17b250aea/docs/architecture.md)

![Understand’s desktop Direct mode with Maps and coverage open and a vertical four-step flow from limit=101 to HTTP 422.](understand-fastapi-diagrams-assets/focus-direct-compact-desktop.png)

*In **Maps and coverage**, follow `101` from top to bottom. FastAPI reads it as text and passes it to Pydantic. Pydantic rejects it because the maximum is `100`, and FastAPI returns HTTP 422. [Enlarge the desktop flow](understand-fastapi-diagrams-assets/focus-direct-compact-desktop.png).*

## 3. Follow the same request in Story mode

**Story mode** explains the same material through an analogy and shows what each part of the story represents.

I switched the same study from **Direct** to **Story**. Understand turned the request into a scene at an intake desk. A visitor hands over a slip marked `limit=101`. The clerk writes `101` in the `limit` box and hands the form to a rule checker. What should come back to the desk?

![Understand’s desktop Story mode with the scene, What this represents, citation buttons, and its inline VectorCraft sequence diagram.](understand-fastapi-diagrams-assets/story-scene-desktop.png)

*Read the arrows on the right, then use **What this represents** on the left to connect the scene to the software. [See the full Story chapter in Understand](understand-fastapi-diagrams-assets/story-chapter-desktop.png).*

The illustration used the summary I pasted into Understand, which is why the panel says the original passage and test output were unavailable for verification. I checked its arrows separately against the pinned FastAPI code and the response from my local test.

The rule checker sends the rejection back to the desk because `101` exceeds `100`. Under **What this represents**, the visitor is the client, the desk is FastAPI, and the rule checker is Pydantic validation.

I opened **Illustrate this scene → Story illustration**, asked for this three-lane layout in the visual brief, and clicked **Render image**. Understand’s VectorCraft workflow rendered the image beside the story.

Two skills guide that workflow. The first turns the scene and teaching goal into a visual brief. The second turns that brief into a drawing plan that VectorCraft renders as a PNG. Story illustrations also use cast guidance for depicting characters. [Design skill](https://github.com/ChaitanyaPandit1998/code-understanding-tool/blob/a2c92761cfef75387091397256d769c17b250aea/skills/design-explanation-visual/SKILL.md) · [VectorCraft composition skill](https://github.com/ChaitanyaPandit1998/code-understanding-tool/blob/a2c92761cfef75387091397256d769c17b250aea/skills/compose-vectorcraft-visual/SKILL.md) · [Story cast guidance](https://github.com/ChaitanyaPandit1998/code-understanding-tool/blob/a2c92761cfef75387091397256d769c17b250aea/skills/compose-vectorcraft-visual/references/story-cast.md)

VectorCraft, the renderer I used for this illustration, is an open-source vector drawing tool from the ArtCraft team. In his AI Engineer CODE Summit 2026 talk, ArtCraft CEO Brandon Thomas explains how the team uses Rust and AI coding agents to build open-source creative tools. [VectorCraft on GitHub](https://github.com/storytold/vectorcraft) · [Watch Brandon Thomas’s talk](https://www.youtube.com/watch?v=UCL4K36SHp0)

## 4. Check what you can predict

Find the arrow from the **Intake desk** to the **Rule checker**. What does FastAPI pass at that point? If the client sends `100`, where does the validation outcome change?

### What happens with `100`?

The validation helper receives the dictionary of collected values. I can see that on **line 780**, where FastAPI passes `value=params_to_process`. With `100`, FastAPI still reads the query value and hands it off in the same way. The outcome changes at the rule check because `100` satisfies `le=100`. In the local run, that request returned **HTTP 200**. [Validation call at the imported commit](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/dependencies/utils.py#L779-L782)

Now imagine the next PR raises the maximum to `101`. I know which rule to look for, what response to expect for that request, and what I’d check in a test. That’s what I want from understanding code I build with AI. When the next change comes along, I can explain what it will do and check that prediction myself.

### What’s next

In the next articles, I’ll show how Understand builds and reviews an explanation, and what we learned from testing its diagrams. One of my favorite examples is a retry diagram that looked convincing until we followed the arrows and found it never showed the retry.

If you’d like to try Understand, grab the code on GitHub and follow the README to run it on your machine. Start with FastAPI PR #12199 in the **Pull request** tab, or bring a public PR you’ve been meaning to read. If you give it a try, let me know what helped, where you got stuck, and what you’d like the tool to do next. [Understand source code and setup](https://github.com/ChaitanyaPandit1998/code-understanding-tool) · [FastAPI PR #12199](https://github.com/fastapi/fastapi/pull/12199)
