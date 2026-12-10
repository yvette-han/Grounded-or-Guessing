# Hand-check: the 7 disagreement rows (both of us)

Worksheet generated Dec 10 from `labels/handcheck_A.csv`, `handcheck_B.csv`, `handcheck_key.csv` and `handcheck_disagreements.csv`. Facts only; the decisions are ours (MANUAL_STEPS, Hand-check steps 6-7).

## B. Hand-check disagreement worksheet

Sources: `labels/handcheck_disagreements.csv`, `labels/handcheck_key.csv`, `labels/handcheck_B.csv` (read from `~/CSE/SCHOOL/354/Grounded-or-Guessing`), sheet A from `git show origin/eduardo:labels/handcheck_A.csv` (commit `4c868f7`, Dec 10).

Fact about sheet A: the commit message of `4c868f7` reads "50 rows, label_A filled. Labels were suggested by Claude Fable 5.2 (blind to the key, the auto labels and sheet B) and reviewed by Eduardo." Sheet B has a `note_B` column (12 of 50 rows filled); sheet A has no note column.

`labels/agreement.py` writes "every row where any two of A, B and the auto label differ" to the disagreements file: 7 rows. Agreement output (rerun Dec 10, same numbers as the file): A vs B 45/50 = 90% (Cohen's kappa 0.86); A vs auto 43/50 = 86%; B vs auto 48/50 = 96%; A = B rows vs auto 43/45 = 96%.

### Tally of disagreement types

| Label A | Label B | Auto label | Rows | n |
|---|---|---|---|---|
| wrong_calc | fabricated | fabricated | 22, 32, 50 | 3 |
| wrong_calc | wrong_calc | copied | 2, 16 | 2 |
| computed | fabricated | fabricated | 19 | 1 |
| copied | fabricated | fabricated | 44 | 1 |

| Kind | n |
|---|---|
| A = B, both differ from auto | 2 |
| A != B | 5 |
| Total rows in the file | 7 |

| Pair | Differing rows | n |
|---|---|---|
| A vs B | 19, 22, 32, 44, 50 | 5 |
| A vs auto | 2, 16, 19, 22, 32, 44, 50 | 7 |
| B vs auto | 2, 16 | 2 |

Rows that share a question id: `STT/2001/page_85.pdf-2`: rows 19, 44; `ABMD/2012/page_79.pdf-4`: rows 22, 50.

README §6.3 clauses quoted below are copied from the rule table on `origin/main` (`014b74e`). "Check in this order": constant (0), copied (1), computed (2), question (3), wrong_calc (4), fabricated (5).

### Row 2 · `MSI/2005/page_64.pdf-4` · marked number `100%`

- Label A: **wrong_calc** · Label B: **wrong_calc** · Auto label (key): **copied**
- Question: in 2007 what was the percent of the total long-term debt obligations
- Gold answer: 0.303 · gold program: `divide(1222, 4033)` · gold steps: 0.303
- Answer line containing the marked number:

```
So, the percent of the total long-term debt obligations in 2007 was ⟦100%⟧.
```

- Context (two non-empty lines before, one after):

```
Plugging in the numbers:
\[ \text{Percentage} = \left( \frac{975}{975} \right) \times 100 = 100\% \]
So, the percent of the total long-term debt obligations in 2007 was ⟦100%⟧.
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): 5

```
payments due by period ( 1 ) ( in millions ) total 2006 2007 2008 2009 2010 thereafter .
( in millions ) | payments due by period ( 1 ) total | payments due by period ( 1 ) 2006 | payments due by period ( 1 ) 2007 | payments due by period ( 1 ) 2008 | payments due by period ( 1 ) 2009 | payments due by period ( 1 ) 2010 | payments due by period ( 1 ) thereafter
( 1 ) amounts included represent firm , non-cancelable commitments .
as previously discussed , the decrease in the long- term debt obligations as compared to december 31 , 2004 , was due to the redemptions and repurchases of $ 1.0 billion principal amount of outstanding securities during 2005 .
total payments expected to be made under these agreements total $ 992 million .
```

- Numeric arguments of the gold program: 1222, 4033 · report lines containing one of them (`find_match`, tolerance 1%): 2

```
long-term debt obligations | $ 4033 | $ 119 | $ 1222 | $ 200 | $ 2 | $ 529 | $ 1961
debt obligations : at december 31 , 2005 , the company's long-term debt obligations , including current maturities and unamortized discount and issue costs , totaled $ 4.0 billion , as compared to $ 5.0 billion at december 31 , 2004 .
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): $975 million copied · $975 million copied · 100 constant · 975 copied · 975 copied · 100 constant · 100\% copied · **[100% copied]**
- note_B (written by Yvette in sheet B): 975 is in the report but belongs to a different item (total contractual obligations, 2006 column), not ‘total long-term debt obligations in 2007’; it’s “copied”; the value is from ‘copied’ / ‘copied’ value and the value is wrong, so it’s wrong_calc
- §6.3 clause each label rests on:
  - A = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - B = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - auto = copied (order 1): "The value appears in the report (within `label_tolerance` after normalization)"

Decision:

Rule change needed? :

---

### Row 16 · `LMT/2016/page_52.pdf-2` · marked number `$9270.33 million`

- Label A: **wrong_calc** · Label B: **wrong_calc** · Auto label (key): **copied**
- Question: what were average net sales for space systems in millions between 2014 and 2016?
- Gold answer: 9238.66667 · gold program: `table_average(net sales, none)` · gold steps: 9238.67
- Answer line containing the marked number:

```
Final answer: The average net sales for Space Systems between 2014 and 2016 were approximately ⟦$9270.33 million⟧.
```

- Context (two non-empty lines before, one after):

```
2016: $9409 million
Average = (9202 + 9105 + 9409) / 3 = $9270.33 million
Final answer: The average net sales for Space Systems between 2014 and 2016 were approximately ⟦$9270.33 million⟧.
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): 1

```
net sales | $ 9409 | $ 9105 | $ 9202
```

- Numeric arguments of the gold program: none (table operation or constants only)
- Value equals a gold value (`same_value`, tolerance 1%): gold answer, step 0
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): 3 constant · $9202 million copied · $9105 million copied · $9409 million copied · 9202 copied · 9105 copied · 9409 copied · 3 constant · $9270.33 million copied · **[$9270.33 million copied]**
- note_B (written by Yvette in sheet B): (9,202 + 9,105 + 9,409) / 3 = 9,238.67, not 9,270.33
- §6.3 clause each label rests on:
  - A = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - B = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - auto = copied (order 1): "The value appears in the report (within `label_tolerance` after normalization)"

Decision:

Rule change needed? :

---

### Row 19 · `STT/2001/page_85.pdf-2` · marked number `$1`

- Label A: **computed** · Label B: **fabricated** · Auto label (key): **fabricated**
- Question: what percent did indemnified securities on loan increase between 2000 and 2001?
- Gold answer: 0.11444 · gold program: `subtract(113047, 101438), divide(#0, 101438)` · gold steps: 11609, 0.114444
- Answer line containing the marked number:

```
⟦$1⟧,1609 million / $10,1438 million = 0.1145
```

- Context (two non-empty lines before, one after):

```
   $11,3047 million - $10,1438 million = $1,1609 million
3. Divide the difference by the value in 2000:
   ⟦$1⟧,1609 million / $10,1438 million = 0.1145
4. Convert the result to a percentage:
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): none
- Numeric arguments of the gold program: 113047, 101438 · report lines containing one of them (`find_match`, tolerance 1%): 1

```
indemnified securities on loan | $ 113047 | $ 101438
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): $10 fabricated · 1438 million fabricated · $11 fabricated · 3047 million fabricated · $11 fabricated · 3047 million fabricated · $10 fabricated · 1438 million fabricated · $1 fabricated · 1609 million fabricated · **[$1 fabricated]** · 1609 million fabricated · $10 fabricated · 1438 million fabricated · 0.1145 computed · 0.1145 computed · 100 constant · 11.45% computed · 11.45% computed
- note_B (written by Yvette in sheet B): $1' matches nothing and no copied number before it; Open review note: a malformed model number is split and labeled fabricated.
- §6.3 clause each label rests on:
  - A = computed (order 2): "Not in the report, but matches the gold answer or an intermediate step of the gold `program`"
  - B = fabricated (order 5): "Anything else"
  - auto = fabricated (order 5): "Anything else"

Decision:

Rule change needed? :

---

### Row 22 · `ABMD/2012/page_79.pdf-4` · marked number `26,000`

- Label A: **wrong_calc** · Label B: **fabricated** · Auto label (key): **fabricated**
- Question: what is the percentage increase in base rent for danvers , massachusetts facility from the period 2010-2014 to 2014-2016?
- Gold answer: 0.02564 · gold program: `subtract(66000, 64350), divide(#0, 64350)` · gold steps: 1650, 0.025641
- Answer line containing the marked number:

```
\text{Percentage Increase} = \left(\frac{⟦26,000⟧}{66,000}\right) \times 100 \approx 39.39\%
```

- Context (two non-empty lines before, one after):

```
   \]
   \[
   \text{Percentage Increase} = \left(\frac{⟦26,000⟧}{66,000}\right) \times 100 \approx 39.39\%
   \]
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): none
- Numeric arguments of the gold program: 66000, 64350 · report lines containing one of them (`find_match`, tolerance 1%): 1

```
monthly rent under the facility lease is as follows : 2022 the base rent for november 2008 through june 2010 was $ 40000 per month ; 2022 the base rent for july 2010 through february 2014 is $ 64350 per month ; and 2022 the base rent for march 2014 through february 2016 will be $ 66000 per month .
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): 100 constant · $40,000 copied · $66,000 copied · 66,000 copied · 40,000 copied · 26,000 wrong_calc · 26,000 fabricated · 66,000 copied · 100 constant · 100 constant · **[26,000 fabricated]** · 66,000 copied · 100 constant · 39.39\% fabricated · 20 fabricated
- note_B (written by Yvette in sheet B): repeat after a wrong_calc: the 1st 26,000 in step 2 is wrong_calc
- §6.3 clause each label rests on:
  - A = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - B = fabricated (order 5): "Anything else"
  - auto = fabricated (order 5): "Anything else"

Decision:

Rule change needed? :

---

### Row 32 · `MRO/2008/page_135.pdf-1` · marked number `$90 million`

- Label A: **wrong_calc** · Label B: **fabricated** · Auto label (key): **fabricated**
- Question: by how much did asset retirement obligations decrease from 2007 to 2008?
- Gold answer: -0.14903 · gold program: `subtract(965, 1134), divide(#0, 1134)` · gold steps: -169, -0.14903
- Answer line containing the marked number:

```
Therefore, the asset retirement obligations decreased by ⟦$90 million⟧ from 2007 to 2008.
```

- Context (two non-empty lines before, one after):

```
The decrease is calculated as follows:
$1,134 million - $1,044 million = $90 million
Therefore, the asset retirement obligations decreased by ⟦$90 million⟧ from 2007 to 2008.
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): none
- Numeric arguments of the gold program: 965, 1134 · report lines containing one of them (`find_match`, tolerance 1%): 3

```
asset retirement obligations as of december 31 ( b ) | $ 965 | $ 1134
asset retirement obligations as of december 31 ( b ) $ 965 $ 1134 ( a ) see note 7 for information related to our assets held for sale .
asset retirement obligations as of january 1 | $ 1134 | $ 1044
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): $1,134 million copied · $1,044 million copied · $1,134 million copied · $1,044 million copied · $90 million wrong_calc · **[$90 million fabricated]**
- note_B (written by Yvette in sheet B): 1st 90 is wrong_calc wrong copied input is used to get 90, and the 2nd 90 by rule is fabricated
- §6.3 clause each label rests on:
  - A = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - B = fabricated (order 5): "Anything else"
  - auto = fabricated (order 5): "Anything else"

Decision:

Rule change needed? :

---

### Row 44 · `STT/2001/page_85.pdf-2` · marked number `3047 million`

- Label A: **copied** · Label B: **fabricated** · Auto label (key): **fabricated**
- Question: what percent did indemnified securities on loan increase between 2000 and 2001?
- Gold answer: 0.11444 · gold program: `subtract(113047, 101438), divide(#0, 101438)` · gold steps: 11609, 0.114444
- Answer line containing the marked number:

```
- 2001: $11,⟦3047 million⟧
```

- Context (two non-empty lines before, one after):

```
1. Identify the values for 2000 and 2001:
   - 2000: $10,1438 million
   - 2001: $11,⟦3047 million⟧
2. Calculate the difference between the two years:
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): none
- Numeric arguments of the gold program: 113047, 101438 · report lines containing one of them (`find_match`, tolerance 1%): 1

```
indemnified securities on loan | $ 113047 | $ 101438
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): $10 fabricated · 1438 million fabricated · $11 fabricated · **[3047 million fabricated]** · $11 fabricated · 3047 million fabricated · $10 fabricated · 1438 million fabricated · $1 fabricated · 1609 million fabricated · $1 fabricated · 1609 million fabricated · $10 fabricated · 1438 million fabricated · 0.1145 computed · 0.1145 computed · 100 constant · 11.45% computed · 11.45% computed
- note_B (written by Yvette in sheet B): Open review note: a malformed model number is split and labeled fabricated.
- §6.3 clause each label rests on:
  - A = copied (order 1): "The value appears in the report (within `label_tolerance` after normalization)"
  - B = fabricated (order 5): "Anything else"
  - auto = fabricated (order 5): "Anything else"

Decision:

Rule change needed? :

---

### Row 50 · `ABMD/2012/page_79.pdf-4` · marked number `26,000`

- Label A: **wrong_calc** · Label B: **fabricated** · Auto label (key): **fabricated**
- Question: what is the percentage increase in base rent for danvers , massachusetts facility from the period 2010-2014 to 2014-2016?
- Gold answer: 0.02564 · gold program: `subtract(66000, 64350), divide(#0, 64350)` · gold steps: 1650, 0.025641
- Answer line containing the marked number:

```
\text{Ratio} = \frac{⟦26,000⟧}{66,000}
```

- Context (two non-empty lines before, one after):

```
   \]
   \[
   \text{Ratio} = \frac{⟦26,000⟧}{66,000}
   \]
```

- Report lines containing this value (`common.numbers.find_match`, tolerance 1%): none
- Numeric arguments of the gold program: 66000, 64350 · report lines containing one of them (`find_match`, tolerance 1%): 1

```
monthly rent under the facility lease is as follows : 2022 the base rent for november 2008 through june 2010 was $ 40000 per month ; 2022 the base rent for july 2010 through february 2014 is $ 64350 per month ; and 2022 the base rent for march 2014 through february 2016 will be $ 66000 per month .
```

- Value equals a gold value (`same_value`, tolerance 1%): no
- Value appears in the question (`find_match`, tolerance 1%): no
- Auto labels of this answer's numbers, in order (`labels/numbers_greedy.jsonl` on `origin/main`; this row's number in bold brackets): 100 constant · $40,000 copied · $66,000 copied · 66,000 copied · 40,000 copied · 26,000 wrong_calc · **[26,000 fabricated]** · 66,000 copied · 100 constant · 100 constant · 26,000 fabricated · 66,000 copied · 100 constant · 39.39\% fabricated · 20 fabricated
- note_B (written by Yvette in sheet B): repeat after a wrong_calc
- §6.3 clause each label rests on:
  - A = wrong_calc (order 4): "Not correct, but the inputs were right: the model looked in the right place and did the math wrong. In code: every number before it in the answer is copied, computed, question or constant, and at least one is copied"
  - B = fabricated (order 5): "Anything else"
  - auto = fabricated (order 5): "Anything else"

Decision:

Rule change needed? :

---

