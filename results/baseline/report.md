# Run `baseline`

Model `gemini-3.5-flash-lite`, prompt `v1`, 30 submissions, 2393 scored fields.

## Summary

| Metric | Value |
|---|---|
| Overall field accuracy | 100.0% |
| Submission exact-match rate | 100.0% |
| Correct / wrong / missing / hallucinated | 2393 / 0 / 0 / 0 |
| Extraction status | ok: 30 |
| Mean input / output tokens | 1059 / 1164 |
| Mean latency | 2.90 s |
| Estimated cost | £0.0032 per submission (£0.10 total) |

## 10 worst fields

| Field | Accuracy | n |
|---|---|---|
| `locations[].address.city` | 100.0% | 141 |
| `locations[].address.country` | 100.0% | 141 |
| `locations[].address.line1` | 100.0% | 141 |
| `locations[].address.postcode` | 100.0% | 141 |
| `locations[].building_value` | 100.0% | 141 |
| `locations[].business_interruption_value` | 100.0% | 141 |
| `locations[].construction` | 100.0% | 141 |
| `locations[].contents_value` | 100.0% | 141 |
| `locations[].location_id` | 100.0% | 141 |
| `locations[].year_built` | 100.0% | 141 |

## Accuracy per field

![Accuracy per field](accuracy_by_field.png)
