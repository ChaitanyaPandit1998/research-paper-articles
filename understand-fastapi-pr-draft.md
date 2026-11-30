# Reading a FastAPI Pull Request with Understand

**What happens if I send `/items/?limit=101` when the endpoint only accepts `limit` values from 1 to 100?** FastAPI’s example gives me a concrete question to take into the pull request. Where does FastAPI read the value from the URL, and where does it apply the model’s rule? [FastAPI’s query parameter example](https://fastapi.tiangolo.com/tutorial/query-param-models/)

In Part 1, I used Understand to check a claim against a five-line passage about the Riemann Hypothesis. This time, I’ll show how to **verify an AI explanation against a real pull request**. I’ll use **FastAPI PR #12199**, which added support for grouping query parameters, cookies, and headers into Pydantic models. We’ll follow one value from the URL to validation, open the code behind the explanation, and check what the tests actually cover. [FastAPI PR #12199](https://github.com/fastapi/fastapi/pull/12199)

## 1. Start with two requests

In `/items/?limit=10`, **`limit`** is a query parameter. It’s a named value after the `?` in the URL. FastAPI’s example defines a **Pydantic model** that groups `limit` with other filters and declares that `limit` must be an integer greater than 0 and at most 100. [FastAPI’s query parameter example](https://fastapi.tiangolo.com/tutorial/query-param-models/)

- **`/items/?limit=10`** falls within the range. The example can return the validated filters.
- **`/items/?limit=101`** exceeds the range. The model should report a validation error for `limit`.

![Two requests compared side by side. The model accepts limit=10, while limit=101 exceeds the upper bound of 100 and produces a validation error.](understand-fastapi-assets/two-query-requests.png)

I can see the rule in the example. The question for the PR is how the string from the URL reaches the model that enforces it.

## 2. Open the pull request in Understand

I selected **Pull request**, pasted the GitHub URL, and clicked **Load PR**. Understand opened a reading plan for revision **`dbe50fd`** with **72 files listed, 66 patches included without local trimming, and 12 chapters**. At this point, the app had organised the imported evidence. I could choose which chapter to generate first.

![Understand’s reading plan for FastAPI PR #12199 showing the revision, initial patch coverage, and chapter list](understand-fastapi-assets/pr-overview.png)

*The overview lists the changes and shows which patches were available on import. The implementation chapter on the left contains the Python diff I want to read.*

I opened **Implementation: fastapi - part 1** because it includes `fastapi/dependencies/utils.py`. That’s where I can follow the move from individual query values to a dictionary that FastAPI passes to model validation. [Changed files](https://github.com/fastapi/fastapi/pull/12199/files)

## 3. Follow the value from the URL to validation

I clicked **Generate this chapter** and opened **Collect the values and validate the model** in the generated explanation. It says that on the single-model path, FastAPI sends the collected values to its validation helper as one dictionary. I clicked **Lines 126–149** to check that claim against the patch.

![Understand’s expanded citation diff showing the FastAPI file path, before and after line numbers, the Open on GitHub link, and the highlighted validation call on lines 779–782](understand-fastapi-assets/pr-citation.png)

*I clicked **Widen diff** to read the highlighted patch. Understand maps the chapter citation to `fastapi/dependencies/utils.py` and shows the line numbers before and after the change. In the app, **Open on GitHub** jumps to the cited lines at the imported commit. [Enlarge the citation screenshot](understand-fastapi-assets/pr-citation.png).*

In the patch, **line 126** looks up a request value. **Line 128** stores it under the model’s field name when the value is present. **Lines 142–145** pass the collected dictionary to the validation helper and return the result and any errors. Those numbers come from Understand’s imported chapter. In the original Python file at the same revision, the validation call and return are on **lines 779–782**. [Validation call in GitHub](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/dependencies/utils.py#L779-L782)

The tutorial’s model defines the limit in one line. [Query parameter example](https://fastapi.tiangolo.com/tutorial/query-param-models/#query-parameters-with-a-pydantic-model)

```python
limit: int = Field(100, gt=0, le=100)
```

The first `100` is the **default** when the request leaves out `limit`. `le=100` sets the **maximum** for a value the caller supplies, and `gt=0` requires it to be positive.

The PR’s tests show the expected responses.

- **`test_query_param_model`** expects **HTTP 200** with `limit=10` and other valid filters.
- **`test_query_param_model_invalid`** sends `limit=150` with two other invalid values. It expects **HTTP 422** with a validation error on `limit` for exceeding 100.

The opening’s `101` is the first integer above that same bound. [Query parameter tests in GitHub](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/tests/test_tutorial/test_query_param_models/test_tutorial001.py#L29-L78)

![Three steps tied to the imported chapter: line 126 looks up limit, line 128 stores it in params_to_process, and lines 142–145 pass the dictionary to validation and return the result and any errors.](understand-fastapi-assets/query-validation.png)

### The same chapter in Story mode

So far, we’ve followed `limit` from the URL. Story mode follows `request-id`, which arrives as an HTTP header. Both examples share the step we just checked. FastAPI collects the values into a dictionary in `request_params_to_args` and passes it to the model’s validation helper.

When I switched **Collect the values and validate the model** from **Direct** to **Story**, Understand turned that step into an intake-desk analogy called *The Header Packet*.

Mina reads the incoming `request-id` header, writes its value under the model field name `request_id`, and hands over a completed packet. In the code, the **packet** is the dictionary FastAPI sends to the validation helper. Under **What this represents**, I can open the cited patch lines and see how each step maps back to the implementation.

I opened **Illustrate this scene**, chose **Story illustration**, and rendered it with VectorCraft. The image shows **lookup before validation**. Look for `R17` on both the incoming `request-id` card and the `request_id` line in Mina’s packet.

![Understand’s Story mode showing Mina’s first scene, its What this represents explanation, three source citations, and the inline VectorCraft illustration of Mina copying R17 from request-id to request_id](understand-fastapi-assets/pr-story-mode.png)

*The story and its VectorCraft illustration appear together in Understand. The citation buttons in the app open the imported FastAPI patch. [Enlarge the Story mode screenshot](understand-fastapi-assets/pr-story-mode.png).*

The illustration’s **Mapping unverified** label refers to the visual generation step. That step used the story and its explanation as input. I checked the technical mapping separately against the cited patch.

## 4. What the review caught

My first explanation was labelled **unreviewed**, so I chose **Review this chapter** to run a separate model check against the patch. That check asked for a correction to the chapter’s example about **HTTP headers**.

- **First draft.** The example showed that FastAPI looks for `request-id` in the incoming request when the model field and its alias are both `request_id` and underscore conversion is enabled.
- **Revised draft.** It also showed that under those assumptions, the OpenAPI builder uses the alias directly, so the published name in the API description is `request_id`.

![The same field and alias, request_id, lead to two names in this example. With underscore conversion enabled, runtime lookup uses request-id. The OpenAPI builder publishes request_id.](understand-fastapi-assets/header-lookup-and-openapi.png)

Understand showed **revised · final check passed**. The app checks that a citation points to available lines. I open those lines to check whether they support the claim. In this case, I looked at the header lookup in `fastapi/dependencies/utils.py` and the name the OpenAPI builder puts in the API description in `fastapi/openapi/utils.py`. [Header lookup in GitHub](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/dependencies/utils.py#L751-L765) · [OpenAPI parameter name in GitHub](https://github.com/fastapi/fastapi/blob/dbe50fd196389097659cab70292c12b2902316e3/fastapi/openapi/utils.py#L129-L134)

## 5. What the imported patches can show

Understand reported **six unavailable patches** even though it listed all 72 changed files. The manifest includes three documentation PNGs and three `__init__.py` files among those unavailable patches. The Python implementation and query-model test patches were available, so I could check the question I brought into the PR.

An included patch contains the changed lines and the surrounding context GitHub supplied. If a claim depends on code outside those lines, I can use the manifest to find another patch or open the full source file at the imported revision.

Back to the opening question. For `/items/?limit=101`, FastAPI passes the query value to the model, which rejects it because the maximum is **100**. I traced the value through the implementation and read the test that exercises the same rule with `150` and expects **HTTP 422**.
