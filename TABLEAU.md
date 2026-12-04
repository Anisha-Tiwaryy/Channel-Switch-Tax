# Building the Tableau Public dashboard

Tableau Public is free (public.tableau.com, desktop app). Everything below uses the CSVs in `outputs/tableau/`. Plan on 2 to 3 hours.

## 1. Connect the data
Open Tableau Public, then go to **Connect > Text file** and pick `conversations.csv`. Add the other CSVs as separate data sources: `response_time_curve.csv`, `per_brand_effect.csv`, `next_best_action.csv` and `covariate_balance.csv`. Check that `opened_at` is a Date & Time field and that `switched` and `repeat_7d` are Boolean.

## 2. Sheets to build

| Sheet | How |
|---|---|
| **Headline KPI** | Text tiles: conversations, brands, % of first replies that switch, matched effect (type it in from `report.md`) |
| **Switch effect by brand** | `per_brand_effect`: `brand` on Rows, `switch_effect` on Columns (bar), sorted, with a reference line at 0 |
| **Response-time curve** | `response_time_curve`: `rt_bucket` on Columns (sort manually: <5m ... >24h), `repeat_7d` and `resolved_public` as a dual-axis line |
| **When brands switch** | `conversations`: HOUR(`opened_at`) on Columns, `brand` on Rows (filter to the top 15 by count), AVG(`switched`) as colour: a heatmap |
| **Next best action** | `next_best_action`: `issue` on Rows, `opening_tone` on Columns, `switch_effect_on_repeat_pts` as colour (diverging, centred on 0), `recommendation` as label |
| **Balance check** | `covariate_balance`: `covariate` on Rows, `smd_before` and `smd_after` as dots, with a reference line at 0.1 |

## 3. Dashboard
Use a 1200 x 900 layout. Put the KPI row on top, the switch effect by brand and next-best-action side by side, then the response-time curve and the heatmap. Add a `brand` filter that applies to all `conversations` sheets. Title it "The Channel-Switch Tax".

## 4. Publish
Go to **File > Save to Tableau Public**. Copy the link into the README (Results section) and onto your resume project line. After this, Tableau no longer needs a "(Familiar)" tag on your resume.
