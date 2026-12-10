# Utilizing Multiple Logistic Regression and Linear Probability Modeling to Understand the Diagnostics of Turnover Intention in the Federal Government

***Christopher Keesee, MPS-IO***

Through using various logistic regression and linear probability modeling to analyze federal employee turnover sentiment, it was found that six variables explain 50% of the model variance in overall turnover intent (Agency transfer + departure). Intrinsic Work Experience & Pay Satisfaction tied for first in the Dominance Analysis. However, when diagnosing what is associated with federal government departure, rather than the inclusion of agency transfer, pay satisfaction was the clear driver in the model. There were only four variables that explained 50% of the model variance.

***Understanding the Business Problem:*** The idea of this research was to determine which variables explain the greatest variance regarding employee turnover intention. Voluntary turnover costs United States businesses approximately $1 trillion every year in additional expenses related to productivity losses and replacement (McFeely & Wigert, 2019). Therefore, this research diagnoses the key reasons associated with increased odds of voluntary turnover intention. This allows federal agencies to reference a workforce development framework to avoid preventable expenses.

***Analytical Approach:*** Given that these models use a categorical binary of voluntary turnover intentions outside of the agency and government, a multiple logistic model was used. This allows for the evaluation of each variable’s odds ratio while holding every other variable in the model constant. A dominance and relative weights analysis was also used to see which variables are responsible for most of the variance of the model. There are four models:

1. Two logistic regression models (One analyzing turnover as agency transfer & departure from federal government & Another analyzing turnover strictly as departure from federal government)
2. Both models would also have linear probability model equivalents to perform Dominance Analyses

***Data Requirements and Collection:*** Public Federal Employee Viewpoint Surveys were analyzed from the Office of Personnel Management. The evaluated 2024 dataset consisted of 674,207 respondents. The 2023 reference dataset consisted of 625,568. The survey consisted of 78 questions from different indexes and performance dimensions, such as the Employee Engagement Index - Intrinsic Work Experience Subindex, Performance Dimension: Goal Oriented - Performance Feedback, etc. There was also information on each respondent regarding which of the 36 federal agency groups they belonged to, along with demographic information such as:

- Age
- Federal Tenure
- Supervisory Status
- Sex
- Military Service
- Disability
- Hispanic Origin
- Race
- Work Modality Related to Telework

***Data Understanding***

**Six Agencies Account for Nearly 54% of the Respondents (2024) by Themselves**

| Agency | Respondents | Cumulative Share |
| :-: | :-: | :-: |
| Homeland Security | 94,177 | 14% |
| Army | 61,640 | 23.1% |
| Health and Human Services | 59,261 | 31.9% |
| Agriculture | 50,695 | 39.4% |
| Treasury | 49,794 | 46.8% |
| Navy | 47,116 | 53.8% |

**Key Demographic Information**

\*Percentages are of all 674,207 respondents. Some groups don’t sum up to 100% due to skips.

| Demographic Group | Category | Respondents |
| :-: | :-: | :-: |
| Age | Under 40 | 151,314 (22.4%) |
| Age | 40 or Older | 441,972 (65.6%) |
| Federal tenure | Ten years or fewer | 276,499 (41.0%) |
| Federal tenure | Eleven to 20 years | 199,531 (29.6%) |
| Federal tenure | More than 20 years | 152,612 (22.6%) |
| Supervisory status | Non-Supervisor/Team Leader | 494,780 (73.4%) |
| Supervisory status | Supervisor/Manager/Executive | 133,618 (19.8%) |
| Sex | Male | 269,549 (40.0%) |
| Sex | Female | 256,446 (38.0%) |
| Military service | Military Service | 158,883 (23.6%) |
| Military service | No Prior Military Service | 469,465 (69.6%) |
| Disability | Yes | 106,979 (15.9%) |
| Disability | No | 495,360 (73.5%) |
| Hispanic origin | Yes | 65,449 (9.7%) |
| Hispanic origin | No | 520,826 (77.3%) |
| Race | Black or African American | 79,992 (11.9%) |
| Race | White | 388,927 (57.7%) |
| Race | Asian | 30,768 (4.6%) |
| Race | Other Groups Collapsed | 34,477 (5.1%) |

**20.6% of Federal Employees Planned to Take Another Job (3.6% outside of the Federal Government). Code B was excluded from modeling due to ambiguity of reasoning/retirement**

| Answer | Code | Respondents | % of All Respondents |
| :-: | :-: | :-: | :-: |
| No | A | 418,426 | 62.1% |
| Yes, other | B | 75,213 | 11.2% |
| Yes, to take another job within the Federal Government | C | 114,655 | 17.0% |
| Yes, to take another job outside the Federal Government | D | 24,004 | 3.6% |
| No answer | - | 41,909 | 6.2% |

***Data Preparation:*** There were 56 questions that ended up being used for modeling. All of the Global Satisfaction Index questions, besides Pay, and the Employee Experience Index questions (Q86-Q90) were excluded given that they measured questions that essentially restate the target variable that we were trying to measure. “Not being satisfied with your job” being associated with turnover is redundant. The question-item scores for each index and dimension were then averaged together for a composite and filtered down to account for collinearity and model compatibility. The Resilience, Innovation, and Communication composites had Variance Inflation Factors that exceeded 5, indicating multicollinearity. The poor performer question included a checkbox that wasn’t compatible with the model. Questions 39 and 47 were questions oriented towards whether the survey results get shared within their organization or not, so they were excluded. This led to 4 final Index Composite Variables, 13 Dimension Composite Variables, 3 Standalones (Q71 Pay, Q37 Mission Success, and Q41 Approval Process), and the telework Dummy variable (Q91). All new variables had Variance Inflation Factors under 5. The 56 survey items behind each variable are listed in [docs/variables.md](docs/variables.md).

***Modeling:***

**Model Fit Comparison**

| Statistic | Agency Transfer + Departure | Departure Only |
| :-: | :-: | :-: |
| Sample Size (n) | 485,203 | 485,203 |
| Outcome = 1 | 118,787 | 20,410 |
| Outcome Rate | 24.5% | 4.2% |
| McFadden Pseudo R-squared | 0.182 | 0.115 |
| Nagelkerke R-squared | 0.273 | 0.134 |
| AUC | 0.784 | 0.772 |
| Linear Probability R-squared (Dominance) | 0.202 | 0.045 |

**Model Comparisons: Type of Turnover**

| Predictor | Agency Transfer & Departure Odds Ratio | Agency Transfer & Departure Dominance % | Departure Only Odds Ratio | Departure Only Dominance % |
| :-: | :-: | :-: | :-: | :-: |
| Intrinsic Work Experience | 0.579 | 11.7% | 0.679 | 10.2% |
| Pay Satisfaction (Q71) | 0.726 | 11.7% | 0.626 | 30.5% |
| Work-Life Support | 0.805 | 7.8% | 0.885 | 5.8% |
| Leaders Lead | 0.821 | 7.5% | 0.859 | 6.6% |
| Recognition | 0.891 | 7.0% | 0.930 | 5.6% |
| Employee Voice | 0.901 | 6.9% | 0.931 | 4.5% |
| Employee Development | 0.938 | 6.1% | 1.034 | 3.7% |
| Supervisors | 0.880 | 5.1% | 1.130 | 1.9% |
| Merit Principles | 0.939 | 4.8% | 1.082 | 2.4% |
| Performance Feedback | 0.950 | 4.0% | 0.924 | 2.5% |
| Performance Resources | 1.004 | 3.7% | 1.141 | 2.5% |
| Approval process (Q41) | 0.929 | 3.4% | 0.854 | 5.0% |
| Autonomy | 1.065 | 3.0% | 1.052 | 1.9% |
| Goal Clarity | 1.066 | 3.0% | 1.037 | 2.7% |
| Mission success (Q37) | 1.029 | 2.7% | 0.949 | 4.0% |
| Accountability | 1.248 | 2.5% | 0.913 | 2.3% |
| Employee Welfare | 1.148 | 2.4% | 1.099 | 2.2% |
| Cooperation | 1.018 | 2.1% | 1.123 | 1.5% |
| Performance Confidence Index | 0.924 | 1.9% | 0.936 | 1.7% |
| Customer Responsiveness | 1.119 | 1.8% | 1.023 | 1.4% |
| Telework (Q91 block) | - | 1.0% | - | 1.2% |

*Note: Odds ratios above one are due to suppression effects rather than practically significant explanations of increasing odds of turnover*

***Evaluation***

Intrinsic Work Experience and Pay Satisfaction are tied for the greatest percentage variance in the linear probability with Agency Transfer and Federal Departure turnover together according to the Dominance Analysis. Six variables explain 50% of the Agency + Departure Turnover Model (R² = 0.202):

1. Intrinsic Work Experience
2. Pay Satisfaction (Q71)
3. Work-Life Support
4. Leaders Lead
5. Recognition
6. Employee Voice

Pay satisfaction comfortably leads the Departure-Only Model at 30.5% of the model’s explained variance. Given the significance of Pay Satisfaction’s share, only 4 variables explain 50% of Departure-Only Turnover (R² = 0.045):

1. Pay Satisfaction (Q71)
2. Intrinsic Work Experience
3. Leaders Lead
4. Work-Life Support

**Agency Transfer + Departure Drivers Reaching 50% Cumulative Variance (Year-by-Year Comparison)**

| Rank | Driver | 2024 % (cumulative) | 2023 % (cumulative) |
| :-: | :-: | :-: | :-: |
| 1 | Intrinsic Work Experience | 11.7 (11.7%) | 12.1 (12.1%) |
| 2 | Pay Satisfaction | 11.7 (23.4%) | 11.6 (23.7%) |
| 3 | Work-Life Support | 7.8 (31.3%) | 7.7 (31.4%) |
| 4 | Leaders Lead | 7.5 (38.7%) | 7.1 (38.5%) |
| 5 | Recognition | 7.0 (45.8%) | 6.9 (45.4%) |
| 6 | Employee Voice | 6.9 (52.6%) | 6.7 (52.1%) |

**Departure Only Drivers Reaching 50% Cumulative Variance (Year-by-Year Comparison)**

| Rank | Driver | 2024 % (cumulative) | 2023 % (cumulative) |
| :-: | :-: | :-: | :-: |
| 1 | Pay Satisfaction | 30.5 (30.5%) | 30.9 (30.9%) |
| 2 | Intrinsic Work Experience | 10.2 (40.6%) | 11.8 (42.7%) |
| 3 | Leaders Lead (2024) / Work-Life Support (2023) | 6.6 (47.2%) | 6.3 (48.9%) |
| 4 | Work-Life Support (2024) / Leaders Lead (2023) | 5.8 (53.1%) | 5.9 (54.8%) |

Full results: [results/Essential_Findings.xlsx](results/Essential_Findings.xlsx)

***Takeaways***

The main takeaway is that a balance of intrinsic motivation, pay satisfaction, work-life support, senior leadership, recognition, and employee voice are the variables that have the strongest association with turnover intentions overall, whether that’s from agency switching or federal departure. Regarding departure-specific outcomes, pay is comfortably the strongest driver that needs to be considered. This aligns with previous literature such as Jeon and Robertson’s 2013 work, which found that pay satisfaction mattered more for resignation than agency transfer (Jeon & Robertson, 2013). These models provide a reference regarding how workforce development should be engineered. Invest in job-designs catered to specific employees for the optimization of intrinsic work experience. Ensure that workers are recognized for their contribution, and ensure that leadership and management are held accountable for relationships with subordinates. Pay isn’t easily changeable, so it’s important for agencies to compensate on other aspects.

Some limitations include correlation not equating to causation. Also, 485,203 of the 674,207 respondents were modeled. Many participants had incomplete or indecisive responses. Lastly, this research is focused on turnover intentions rather than turnover itself. The next step is to apply this intention data to practical result outcomes. Note that artificial intelligence agents, specifically Muse from Meta and Claude from Anthropic, were orchestrated in a collaborative effort during the data plumbing and modeling process. The study design and specifications for each step were conducted by me.

## Data

Public Federal Employee Viewpoint Survey (FEVS) data from the U.S. Office of Personnel Management (public domain).

1. Download the 2024 and 2023 public release files from https://www.opm.gov/fevs/public-data-file
2. Place them in `data/raw/` as:
   - `2024_OPM_FEVS_PRDF_rv20261007.csv`
   - `2023_OPM_FEVS_PRDF_Redacted.csv`

Raw and processed data are not included in this repo due to file size. The OPM codebook is in [docs/](docs/).

## How to Run

Requires Python 3.12. From the repo's main folder:

```
pip install -r requirements.txt
python code/01_prepare_data.py
python code/02_build_composites.py
python code/03_agency_transfer_departure_model.py
python code/04_departure_only_model.py
python code/05_dominance.py
python code/06_robustness.py
python code/07_replication_2023.py
python code/08_destination_model.py
```

Results save to `results/`. The full results are already included there, so you can view them without rerunning anything.

## Works Cited

Jeon, S. H., & Robertson, P. J. (2013). Should I stay or should I go: The impact of public duty motivation on turnover intentions. *Korean Journal of Policy Studies*, *28*(2), 1–24. https://doi.org/10.52372/kjps28201

McFeely, S., & Wigert, B. (2019, March 13). *This fixable problem costs U.S. businesses $1 trillion*. Gallup. https://www.gallup.com/workplace/247391/fixable-problem-costs-businesses-trillion.aspx

U.S. Office of Personnel Management. (2023, 2024). *Federal Employee Viewpoint Survey public release data file* [Data set]. https://www.opm.gov/fevs/public-data-file

## Tools

Python (pandas, NumPy, SciPy, statsmodels, scikit-learn).

## License

MIT. See `LICENSE`.
