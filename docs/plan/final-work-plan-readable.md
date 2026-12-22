# Thesis work plan, in plain language

This is the readable version of `final-work-plan.md`. It says the same things with less jargon. The technical version has the exact numbers and rules.

## The big picture

The thesis asks one question: **when a model gets inputs that are messy, unreliable or missing, how should it decide what to trust?**

The work has three parts, each building on the last:

1. **Chapter 4: Which way of combining the two satellite sensors holds up best when things go wrong?** We compare six ways of combining radar (SAR) and optical images, and see which one still works when clouds, noise or missing sensors hit.
2. **Chapter 5: Does the best method still work when the input is partly missing?** We check which spectral bands matter most, and whether the model shifts its attention to radar when optical bands are gone.
3. **Chapter 6: Can the model tell us how much to trust each sensor?** We teach it to output a trust score, and check whether that score is honest. A score of 30% should mean that sensor is unhelpful about 30% of the time.

Each chapter depends on the one before. If time runs short, we drop from the end, and the thesis still holds together.

## Decisions already made

- **The model is a transformer.** We use a pretrained model (ViT-S) that was already trained on about a million satellite images. We do not train one from scratch, because we do not have enough data for that.
- **We use 15% of the dataset for most experiments.** That is about 36,000 training images. The full dataset is used only at the very end to confirm the best results.
- **Images are resized to 128 pixels.** This keeps the cost manageable.
- **We report two scores:** the main one is macro-F1 at a fixed threshold, and we also report a threshold-free score (macro-mAP). If they disagree on which method is better, we say so.
- **Chapter 5 is an analysis, not a claim that the model can handle any sensor.** Several papers already claim that. Our contribution is asking which bands carry the load and whether the model reallocates trust when they are removed.
- **We rename the "temporal" test to "cross-modal conflict".** Taking radar from a different spot on the ground is a content mismatch, not a timing shift. Calling it temporal would be misleading.

## Chapter 4: comparing the six methods

**What we compare.** Optical images alone. Radar alone. Early mixing (stacking both before the model). Late mixing (two separate models whose answers are combined). Two "gate" methods that learn how much to trust each sensor, one gate for the whole image and one per small area.

**Two training styles.** One group trains on clean images only. The other also sees images with clouds or missing sensors during training. Without the second group, the gate methods cannot learn anything about bad inputs, so we cannot test whether they help. This is the key fix from the pilot.

**What we expect.**
- Mixing the two sensors helps only a little when everything is clean.
- Under heavy damage, the gates should help, but only if they were trained on damaged inputs.
- A gate that looks at small areas should help most when clouds cover only part of the image, and less when noise covers the whole image.

**How we decide.** We only claim a difference if the results from the three runs do not overlap. For each claim we write down, before running anything, what result would make us reject it.

**Which methods carry forward.** We carry forward the two best methods. If a third method is close to the second, we carry that one too. Chapters 5 and 6 are built on these.

**Cost.** About 36 GPU-hours for the main comparison, around 140 to 185 in total for all three chapters, with a safety margin. Free Kaggle GPU time covers most of it.

**If the simple method wins.** A fixed-weight method winning is a valid result. In that case the plan carries the best flexible method forward for Chapters 5 and 6, and we report the difference honestly.

## Chapter 5: which bands matter

**What we do.** We group the satellite bands into six groups (for example, red-edge, or infrared). We train the model to work with some groups missing, and then test how much each group contributes.

**Questions we ask.**
- Do two or three band groups carry most of the performance?
- When optical bands are removed, does the model lean more on radar?
- If we hide the shortwave infrared bands during training and test without them, can the model compensate with other bands?

**What it is not.** It is not a claim that the model works with any sensor. Other research groups already do that.

**Cost.** About 25 to 35 GPU-hours.

## Chapter 6: can the model tell us how much to trust each sensor

**What we do.** We add a small output that says how reliable each sensor is, for each image and for each small area. We train it on the damage we added ourselves, so we always know the true answer.

**What we check.**
- Is a stated 30% trust actually right about 30% of the time?
- On a partly cloudy image, does the low-trust area match where the clouds really are?
- Does the trust score still make sense on types of damage it never saw in training?

**What is new.** Other work already estimates trust for each sensor. Our contribution is checking that trust against damage we control, and checking it spatially against real cloud masks.

**Cost.** About 15 to 20 GPU-hours.

## Showing how the model works inside

We want pictures, not just numbers, so the examiner and we can see what the model is doing. Planned visuals:

- **Which sensor it trusts, and when.** For each image, a map showing how much weight went to radar versus optical, across the image. Under clouds, does the map go dark exactly where the clouds are?
- **Where it looks.** Attention maps: which parts of the image the model focuses on for its decision.
- **How trust changes with damage.** A curve showing trust falling as clouds or noise increase, for each method side by side.
- **Band importance.** A chart of how much each band group contributes, and how the model's weights shift when a group is removed.
- **Calibration.** Reliability diagrams showing whether stated trust matches reality.

Each visual should be produced by a script in the repo, so it can be regenerated from the saved results.

## Chapter 7 (optional)

If time allows, we test whether an attacker can fool the trust score. The question is whether the trust score notices a deliberate attack, or only notices ordinary damage like clouds. This is the least explored question in the plan, so it is worth doing if we get there.

## Timeline

- **Weeks 1 to 2:** Check that our setup gives the right results on a known benchmark. Fix the noise simulation. Speed up data loading. Nothing else starts until these checks pass.
- **Weeks 2 to 3:** A quick first run of all six methods, to check that the pipeline works with the transformer.
- **Weeks 3 to 5:** The main comparison, with three runs per method and per training style.
- **Week 6:** Pick the two methods to carry forward (plus a close third, if there is one), and run any extra fixes the results call for.
- **Weeks 6 to 8:** Chapter 5.
- **Weeks 8 to 9:** Chapter 6.
- **Week 10:** Final check on the full dataset, if the free GPU time has run out.

## Choosing the main score: pros and cons

| Score | Pros | Cons |
|---|---|---|
| **Macro-F1 at a fixed threshold** | Easy to explain. It is what the plan has used, and what published comparisons often report. | Depends on the threshold. A model can rank classes well and still score low if its scores sit below the threshold, so rare classes can look broken when they are not. |
| **Macro-mAP (threshold-free)** | Measures ranking quality, so it is not affected by threshold choice. Holds up better with rare classes. | Less familiar to some readers, and harder to explain in one sentence. Does not show what the model would predict in practice. |

Our plan: report both, pre-register macro-F1 as the main score, and treat any disagreement between the two rankings as a finding. A method that ranks well but scores poorly on macro-F1 suggests a threshold problem, which is itself worth describing in the thesis.

## Decisions

1. **Which two methods carry forward:** the two best, plus a third if it is close to the second. Decided.
2. **Chapter 5 framing:** analysis of band importance and reallocation, not a claim to handle any sensor. Decided.
3. **Main score:** see the pros and cons above. Macro-F1 is pre-registered as the main score; macro-mAP is reported alongside it. Decided, with both reported.
4. **Timing-shift test:** not adding it. Decided.
5. **Paying for the full-dataset runs:** we will see. Open, and it depends on how the free GPU time runs out.

## Things we could not confirm

- The claim that a supervised ViT reaches 86.4 mAP on this data. We could not find a source, and a published benchmark contradicts it. We do not use it.
- Some exact settings in a few recent papers. We have marked these in the technical plan.
- Cost figures are estimates. The first run will tell us the real numbers.
