# B5, part A: the 10 false positives and where `wrong_calc` falls (Eduardo)

Worksheet generated Dec 10 from `analysis/figures/b5_examples.md` and `.csv`. The data in each block is mechanical output of the repo's own code. The explanations are ours to write (README §3): fill in each "My explanation" line, then the pattern, then where `wrong_calc` falls.

## C. B5 false-positive worksheet (task A-8, Eduardo)

Source: `analysis/figures/b5_examples.csv` and `b5_examples.md` on `origin/main` (`014b74e`), written by `python analysis/errors.py` (defaults: `--pick random`, `-n 10`, seed 0). Detector: `lookback_hf`; threshold 0.2739 (val-tuned, from `detector/results.csv`, task `hallucinated`). Definition in `analysis/errors.py`: false positives = "copied or computed numbers it flags (score >= its val-tuned threshold)", test split. `MANUAL_STEPS.md` A-8: "In `analysis/notes/b5_A.md`, explain each of the 10 false positives, then the pattern, then where `wrong_calc` falls."

| # | Setting | id | Number | Label | Score | Threshold | Score − threshold | Report lines with value |
|---|---|---|---|---|---|---|---|---|
| 1 | greedy | `LKQ/2007/page_82.pdf-1` | `$173,000` | computed | 0.730 | 0.274 | +0.456 | 0 |
| 2 | greedy | `HII/2017/page_47.pdf-1` | `4.2%` | computed | 0.415 | 0.274 | +0.141 | 0 |
| 3 | beam5 | `AAL/2018/page_13.pdf-4` | `$23,586 million` | copied | 0.593 | 0.274 | +0.319 | 1 |
| 4 | temp07 | `PNC/2012/page_100.pdf-3` | `$184 million` | computed | 0.416 | 0.274 | +0.142 | 0 |
| 5 | temp07 | `AWK/2018/page_98.pdf-2` | `0.2354` | computed | 0.553 | 0.274 | +0.279 | 0 |
| 6 | temp12 | `FIS/2016/page_64.pdf-3` | `-5.32%` | computed | 0.443 | 0.274 | +0.169 | 0 |
| 7 | temp12 | `UNP/2010/page_21.pdf-2` | `0.1839` | computed | 0.944 | 0.274 | +0.670 | 0 |
| 8 | topp09 | `AAL/2013/page_15.pdf-3` | `6,200` | copied | 0.282 | 0.274 | +0.008 | 1 |
| 9 | topp09 | `ZBH/2008/page_84.pdf-4` | `-3.21%` | computed | 0.514 | 0.274 | +0.241 | 0 |
| 10 | topp09 | `LKQ/2007/page_76.pdf-2` | `46.98%` | computed | 0.314 | 0.274 | +0.040 | 0 |

Counts among the 10: by label computed 8, copied 2; by setting greedy 2, beam5 1, temp07 2, temp12 2, topp09 3.

Score summary per label on the test split (`analysis/figures/b5_scores_by_label.csv`; figure: `analysis/figures/b5_scores_by_label.png`):

| Label | n | Mean | q25 | Median | q75 | Share flagged |
|---|---|---|---|---|---|---|
| copied | 3812 | 0.102 | 0.012 | 0.035 | 0.114 | 11.2% |
| computed | 740 | 0.406 | 0.278 | 0.391 | 0.516 | 75.4% |
| constant | 1323 | 0.391 | 0.219 | 0.389 | 0.539 | 67.3% |
| wrong_calc | 229 | 0.492 | 0.297 | 0.492 | 0.680 | 76.9% |
| fabricated | 1291 | 0.620 | 0.430 | 0.650 | 0.841 | 87.4% |

### False positive 1 · computed `$173,000` · greedy · `LKQ/2007/page_82.pdf-1`

- id: `LKQ/2007/page_82.pdf-1` · setting: greedy
- Number: `$173,000` · auto label: computed
- Score: 0.7296 · threshold: 0.2739 · score − threshold: +0.4557
- Question: what was the average we sublease rental income from 2005 to 2007
- Gold answer: 86501.5 · gold program: `add(54000, 70000), add(49000, #0), add(#1, const_3), divide(#2, const_2)` · gold steps: 124000, 173000, 173003, 86501.5
- Number equals gold: step 1, step 2
- Numbers in this answer (auto labels, in order): $54,000 copied · $70,000 copied · $49,000 copied · $54,000 copied · $70,000 copied · $49,000 copied · $173,000 computed · 3 constant · $173,000 computed · 3 constant · $57,666.67 wrong_calc · $57,666.67 fabricated
- Answer snippet (two non-empty lines before the marked line, one after):

```
- 2005: $49,000
Sum of rental income:
$54,000 + $70,000 + $49,000 = ⟦$173,000⟧
Number of years:
```

- Full answer (number marked ⟦ ⟧):

```
To calculate the average sublease rental income from 2005 to 2007, we need to sum the rental income for each year and then divide by the number of years.

From the report:
- 2007: $54,000
- 2006: $70,000
- 2005: $49,000

Sum of rental income:
$54,000 + $70,000 + $49,000 = ⟦$173,000⟧

Number of years:
3

Average rental income:
$173,000 / 3 = $57,666.67

Therefore, the average sublease rental income from 2005 to 2007 was $57,666.67.
```

- Report lines with this value: none

My explanation:

---

### False positive 2 · computed `4.2%` · greedy · `HII/2017/page_47.pdf-1`

- id: `HII/2017/page_47.pdf-1` · setting: greedy
- Number: `4.2%` · auto label: computed
- Score: 0.4149 · threshold: 0.2739 · score − threshold: +0.1410
- Question: what was the return on total assets during 2013?
- Gold answer: 0.04216 · gold program: `divide(261, 6190)` · gold steps: 0.0421648
- Number equals gold: answer, step 0
- Numbers in this answer (auto labels, in order): $261 million copied · $6190 million copied · 261 copied · 6190 copied · 0.042 computed · 100 constant · 0.042 computed · 100 constant · 4.2\% computed · 4.2% computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
To express this as a percentage, we multiply by 100:
\[ \text{ROA} \approx 0.042 \times 100 = 4.2\% \]
So, the return on total assets during 2013 was approximately ⟦4.2%⟧.
```

- Full answer (number marked ⟦ ⟧):

```
To calculate the return on total assets (ROA) for 2013, we need to use the following formula:

\[ \text{ROA} = \frac{\text{Net earnings (loss)}}{\text{Total assets}} \]

From the report, we can see the following data for 2013:

- Net earnings (loss) for 2013: $261 million
- Total assets for 2013: $6190 million

Now, let's plug these values into the formula:

\[ \text{ROA} = \frac{261}{6190} \approx 0.042 \]

To express this as a percentage, we multiply by 100:

\[ \text{ROA} \approx 0.042 \times 100 = 4.2\% \]

So, the return on total assets during 2013 was approximately ⟦4.2%⟧.
```

- Report lines with this value: none

My explanation:

---

### False positive 3 · copied `$23,586 million` · beam5 · `AAL/2018/page_13.pdf-4`

- id: `AAL/2018/page_13.pdf-4` · setting: beam5
- Number: `$23,586 million` · auto label: copied
- Score: 0.5928 · threshold: 0.2739 · score − threshold: +0.3189
- Question: what was the total aircraft fuel expense from 2016 to 2018 in millions
- Gold answer: 23586.0 · gold program: `add(9896, 7510), add(#0, 6180)` · gold steps: 17406, 23586
- Number equals gold: answer, step 1
- Numbers in this answer (auto labels, in order): $9,896 million copied · $7,510 million copied · $6,180 million copied · $9,896 copied · $7,510 copied · $6,180 copied · $23,586 million copied · $23,586 million copied
- Answer snippet (two non-empty lines before the marked line, one after):

```
2017: $7,510 million
2016: $6,180 million
Total = $9,896 + $7,510 + $6,180 = ⟦$23,586 million⟧
Therefore, the total aircraft fuel expense from 2016 to 2018 was $23,586 million.
```

- Full answer (number marked ⟦ ⟧):

```
To calculate the total aircraft fuel expense from 2016 to 2018, we need to sum the aircraft fuel expenses for each of those years:

2018: $9,896 million
2017: $7,510 million
2016: $6,180 million

Total = $9,896 + $7,510 + $6,180 = ⟦$23,586 million⟧

Therefore, the total aircraft fuel expense from 2016 to 2018 was $23,586 million.
```

- Report lines with this value: 1

```
2018 | 4447 | $ 2.23 | $ 9896 | 23.6% ( 23.6 % )
```

My explanation:

---

### False positive 4 · computed `$184 million` · temp07 · `PNC/2012/page_100.pdf-3`

- id: `PNC/2012/page_100.pdf-3` · setting: temp07
- Number: `$184 million` · auto label: computed
- Score: 0.4155 · threshold: 0.2739 · score − threshold: +0.1416
- Question: how many total private investor repurchase claims were there in 2011 and 2012 combined , in millions?
- Gold answer: 184.0 · gold program: `add(74, 110)` · gold steps: 184
- Number equals gold: answer, step 0
- Numbers in this answer (auto labels, in order): $110 million copied · $74 million copied · $110 million copied · $74 million copied · $184 million computed · $184 million computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
   Private investors: $74 million
4. Summing these amounts together:
   $110 million + $74 million = ⟦$184 million⟧
Therefore, the total number of private investor repurchase claims in 2011 and 2012 combined was $184 million.
```

- Full answer (number marked ⟦ ⟧):

```
To find the total number of private investor repurchase claims in 2011 and 2012 combined:

1. From the report, we need to add the private investor repurchase claims for both years.

2. For 2011:
   Private investors: $110 million

3. For 2012:
   Private investors: $74 million

4. Summing these amounts together:
   $110 million + $74 million = ⟦$184 million⟧

Therefore, the total number of private investor repurchase claims in 2011 and 2012 combined was $184 million.
```

- Report lines with this value: none

My explanation:

---

### False positive 5 · computed `0.2354` · temp07 · `AWK/2018/page_98.pdf-2`

- id: `AWK/2018/page_98.pdf-2` · setting: temp07
- Number: `0.2354` · auto label: computed
- Score: 0.5532 · threshold: 0.2739 · score − threshold: +0.2793
- Question: what percentage of total capital expenditures were related to general structure and equipment in 2018?
- Gold answer: 0.23392 · gold program: `divide(371, 1586)` · gold steps: 0.233922
- Number equals gold: answer, step 0
- Numbers in this answer (auto labels, in order): $1586 million copied · $371 million copied · 100 constant · $371 million copied · $1586 million copied · 0.2354 computed · 0.2354 computed · 100 constant · 23.54% computed · 23.54% computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
   (Amount spent on general structure and equipment / Total capital expenditures) * 100
   $371 million / $1586 million = 0.2354
   ⟦0.2354⟧ * 100 = 23.54%
Therefore, the percentage of total capital expenditures related to general structure and equipment in 2018 was 23.54%.
```

- Full answer (number marked ⟦ ⟧):

```
To find the percentage of total capital expenditures related to general structure and equipment in 2018, we need to follow these steps:

1. Identify the total capital expenditures for 2018 as stated in the report:
   Total capital expenditures for 2018: $1586 million

2. Identify the amount spent on general structure and equipment in 2018:
   General structure and equipment: $371 million

3. Calculate the percentage:
   (Amount spent on general structure and equipment / Total capital expenditures) * 100

   $371 million / $1586 million = 0.2354

   ⟦0.2354⟧ * 100 = 23.54%

Therefore, the percentage of total capital expenditures related to general structure and equipment in 2018 was 23.54%.
```

- Report lines with this value: none

My explanation:

---

### False positive 6 · computed `-5.32%` · temp12 · `FIS/2016/page_64.pdf-3`

- id: `FIS/2016/page_64.pdf-3` · setting: temp12
- Number: `-5.32%` · auto label: computed
- Score: 0.4427 · threshold: 0.2739 · score − threshold: +0.1688
- Question: what was the percentage change in total trade receivables net from 2015 to 2016?
- Gold answer: -0.05315 · gold program: `subtract(1639, 1731), divide(#0, 1731)` · gold steps: -92, -0.0531485
- Number equals gold: answer, step 1
- Numbers in this answer (auto labels, in order): $1639 million copied · $1731 million copied · $1639 million copied · $1731 million copied · -$92 million computed · 100 constant · -92 million computed · 1731 million copied · 100 constant · -0.053239 computed · 1 constant · 100 constant · -5.32% computed · -5.32% computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
= [(-92 million / 1731 million) * 100]
= (-0.053239 / 1) * 100
≈ ⟦-5.32%⟧
Therefore, the percentage change in total trade receivables net from 2015 to 2016 was approximately -5.32%.
```

- Full answer (number marked ⟦ ⟧):

```
To find the percentage change in total trade receivables net from 2015 to 2016:

1. Total trade receivables net in 2016: $1639 million
2. Total trade receivables net in 2015: $1731 million

First, find the difference:
$1639 million - $1731 million = -$92 million

Then, calculate the percentage change using the formula:
Percentage change = [(change in value / base value) * 100]

= [(-92 million / 1731 million) * 100]

= (-0.053239 / 1) * 100

≈ ⟦-5.32%⟧

Therefore, the percentage change in total trade receivables net from 2015 to 2016 was approximately -5.32%.
```

- Report lines with this value: none

My explanation:

---

### False positive 7 · computed `0.1839` · temp12 · `UNP/2010/page_21.pdf-2`

- id: `UNP/2010/page_21.pdf-2` · setting: temp12
- Number: `0.1839` · auto label: computed
- Score: 0.9443 · threshold: 0.2739 · score − threshold: +0.6705
- Question: for the quarter ended december 312010 what was percent of the total number of shares attested to upc by employees to pay stock option exercise prices
- Gold answer: 0.18383 · gold program: `divide(563220, 3063816)` · gold steps: 0.18383
- Number equals gold: answer, step 0
- Numbers in this answer (auto labels, in order): 0.1839 computed · ((-133) fabricated
- Answer snippet (two non-empty lines before the marked line, one after):

```
⟦0.1839⟧ plantedaco((-133)bn(/11kn(aux,out(10mx(m(n^jtag(rac)s(judwr)b/day))/(89ny(jmx/cze_CHIP)A(must(eq/dr(g(case)y(j/j/201f ~/.rd(5bs(.10mx/n(factor(eq(j/y(d(EXG|pj_ $.$c(kentur)on/ua_svpool,d Hyr/7ro,Wdy.set markup (rec(LNG/building_L.com./$UGit妤con(formData_nnulf(crG/sp/wpSh(/image[name alkal>(sss(()```document(('.itia = $('cgionce{-Keyword-table(application_discr=jdVD.mongodb_metaagSin/wi(obj/selectEObject(( resultant[ntub,akidp/a("\$" consider). {}",cl"-yfinderify}".spilled(openâ�
```

- Full answer (number marked ⟦ ⟧):

```
⟦0.1839⟧ plantedaco((-133)bn(/11kn(aux,out(10mx(m(n^jtag(rac)s(judwr)b/day))/(89ny(jmx/cze_CHIP)A(must(eq/dr(g(case)y(j/j/201f ~/.rd(5bs(.10mx/n(factor(eq(j/y(d(EXG|pj_ $.$c(kentur)on/ua_svpool,d Hyr/7ro,Wdy.set markup (rec(LNG/building_L.com./$UGit妤con(formData_nnulf(crG/sp/wpSh(/image[name alkal>(sss(()```document(('.itia = $('cgionce{-Keyword-table(application_discr=jdVD.mongodb_metaagSin/wi(obj/selectEObject(( resultant[ntub,akidp/a("\$" consider). {}",cl"-yfinderify}".spilled(openâ�
```

- Report lines with this value: none

My explanation:

---

### False positive 8 · copied `6,200` · topp09 · `AAL/2013/page_15.pdf-3`

- id: `AAL/2013/page_15.pdf-3` · setting: topp09
- Number: `6,200` · auto label: copied
- Score: 0.2820 · threshold: 0.2739 · score − threshold: +0.0081
- Question: what is the ratio of the total flight attendants to passenger service personnel
- Gold answer: 1.08297 · gold program: `divide(24800, 22900)` · gold steps: 1.08297
- Number equals gold: no
- Numbers in this answer (auto labels, in order): 15,000 copied · 6,200 copied · 15,000 copied · 6,200 copied · 2.423 wrong_calc · 2.42 fabricated
- Answer snippet (two non-empty lines before the marked line, one after):

```
To calculate the ratio of total flight attendants to passenger service personnel, we need to use the following numbers from the report:
Total flight attendants: 15,000
Passenger service personnel: ⟦6,200⟧
The formula to find the ratio is:
```

- Full answer (number marked ⟦ ⟧):

```
To calculate the ratio of total flight attendants to passenger service personnel, we need to use the following numbers from the report:

Total flight attendants: 15,000
Passenger service personnel: ⟦6,200⟧

The formula to find the ratio is:
\[ \text{Ratio} = \frac{\text{Total flight attendants}}{\text{Passenger service personnel}} \]

Plugging in the values:
\[ \text{Ratio} = \frac{15,000}{6,200} \]

\[ \text{Ratio} = 2.423 \]

So, the ratio of the total flight attendants to passenger service personnel is approximately 2.42.
```

- Report lines with this value: 1

```
passenger service personnel | 10300 | 6200 | 6400 | 22900
```

My explanation:

---

### False positive 9 · computed `-3.21%` · topp09 · `ZBH/2008/page_84.pdf-4`

- id: `ZBH/2008/page_84.pdf-4` · setting: topp09
- Number: `-3.21%` · auto label: computed
- Score: 0.5145 · threshold: 0.2739 · score − threshold: +0.2406
- Question: what was the percentage change in weighted average shares outstanding for diluted net earnings per share from 2006 to 2007?
- Gold answer: -0.03219 · gold program: `subtract(237.5, 245.4), divide(#0, 245.4)` · gold steps: -7.9, -0.0321923
- Number equals gold: answer, step 1
- Numbers in this answer (auto labels, in order): $245.4 million copied · $237.5 million copied · 100 constant · 237.5 copied · 245.4 copied · 245.4 copied · 100 constant · 237.5 copied · 245.4 copied · -7.9 computed · -7.9 computed · 245.4 copied · 100 constant · -3.21\% computed · -3.21% computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
   \text{Percentage Change} = \left( \frac{-7.9}{245.4} \right) \times 100 \approx -3.21\%
   \]
Therefore, the percentage change in weighted average shares outstanding for diluted net earnings per share from 2006 to 2007 was approximately ⟦-3.21%⟧.
```

- Full answer (number marked ⟦ ⟧):

```
To find the percentage change in weighted average shares outstanding for diluted net earnings per share from 2006 to 2007:

1. From 2006, the weighted average shares outstanding for diluted net earnings per share is $245.4 million.
2. From 2007, the weighted average shares outstanding for diluted net earnings per share is $237.5 million.
3. The formula to calculate the percentage change is:
   \[
   \text{Percentage Change} = \left( \frac{\text{New Value} - \text{Old Value}}{\text{Old Value}} \right) \times 100
   \]
4. Plugging in the numbers:
   \[
   \text{Percentage Change} = \left( \frac{237.5 - 245.4}{245.4} \right) \times 100
   \]
5. Calculate the difference:
   \[
   \text{Difference} = 237.5 - 245.4 = -7.9
   \]
6. Calculate the percentage change:
   \[
   \text{Percentage Change} = \left( \frac{-7.9}{245.4} \right) \times 100 \approx -3.21\%
   \]

Therefore, the percentage change in weighted average shares outstanding for diluted net earnings per share from 2006 to 2007 was approximately ⟦-3.21%⟧.
```

- Report lines with this value: none

My explanation:

---

### False positive 10 · computed `46.98%` · topp09 · `LKQ/2007/page_76.pdf-2`

- id: `LKQ/2007/page_76.pdf-2` · setting: topp09
- Number: `46.98%` · auto label: computed
- Score: 0.3136 · threshold: 0.2739 · score − threshold: +0.0397
- Question: what was the percentage change in rental expense from 2006 to 2007?
- Gold answer: 0.47312 · gold program: `subtract(27.4, 18.6), divide(#0, 18.6)` · gold steps: 8.8, 0.473118
- Number equals gold: answer, step 1
- Numbers in this answer (auto labels, in order): $18.6 million copied · $27.4 million copied · $27.4 million copied · $18.6 million copied · $8.8 million computed · 100 constant · $8.8 million computed · $18.6 million copied · 100 constant · 0.4698 computed · 100 constant · 46.98% computed · 46.98% computed
- Answer snippet (two non-empty lines before the marked line, one after):

```
   Percentage change = ($8.8 million / $18.6 million) * 100
5. Calculate the final percentage change:
   Percentage change = 0.4698 * 100 ≈ ⟦46.98%⟧
The percentage change in rental expense from 2006 to 2007 was approximately 46.98%.
```

- Full answer (number marked ⟦ ⟧):

```
To calculate the percentage change in rental expense from 2006 to 2007, we need to follow these steps:

1. Identify the rental expense for 2006: $18.6 million
2. Identify the rental expense for 2007: $27.4 million
3. Calculate the difference between 2007 and 2006 rental expenses:
   Difference = Rental expense for 2007 - Rental expense for 2006
   Difference = $27.4 million - $18.6 million = $8.8 million

4. Calculate the percentage change using the formula:
   Percentage change = (Difference / Rental expense for 2006) * 100
   Percentage change = ($8.8 million / $18.6 million) * 100

5. Calculate the final percentage change:
   Percentage change = 0.4698 * 100 ≈ ⟦46.98%⟧

The percentage change in rental expense from 2006 to 2007 was approximately 46.98%.
```

- Report lines with this value: none

My explanation:

---
