# PBS Utah Donor Prediction Project

MSBA capstone project focused on using predictive modeling, donor segmentation, and business analytics to address PBS Utah's revenue shortfall following the loss of federal funding in 2025. Our group developed a recommended approach to donor prediction and targeted outreach, focusing on donors with the potential to contribute between $1,200 and $25,000 annually.

**Data Disclaimer:** All datasets used throughout this project were simulated and provided by the University of Utah's Master of Science in Business Analytics (MSBA) program for educational purposes. No actual PBS Utah donor data was used. All analytical findings, model results, and business recommendations are based on simulated data and should not be interpreted as actual PBS Utah donor behavior or fundraising outcomes.

## Project Overview

**University of Utah | David Eccles School of Business**

- **Program:** Master of Science in Business Analytics (MSBA)
- **Course:** IS 6813 – Capstone Project
- **Semester:** Fall 2026
- **Client:** PBS Utah
- **Project Focus:** Predictive Modeling, Donor Analytics, and Business Strategy

## Table of Contents

- [Business Problem and Project Objectives](#business-problem-and-project-objectives)
- [Analytical Methodology and Proposed Solution](#analytical-methodology-and-proposed-solution)
  - [Exploratory Data Analysis](#exploratory-data-analysis)
  - [Model 1: Donor Prediction Using Logistic Regression](#model-1-donor-prediction-using-logistic-regression)
  - [Model 2: Donor Outreach Using Uplift Modeling](#model-2-donor-outreach-using-uplift-modeling)
  - [Outreach Optimization and Determining the Optimal Threshold](#outreach-optimization-and-determining-the-optimal-threshold)
- [Individual Contributions](#individual-contributions)
  - [Data Preparation and Exploratory Data Analysis](#data-preparation-and-exploratory-data-analysis)
  - [Unsupervised Learning and Donor Segmentation](#unsupervised-learning-and-donor-segmentation)
  - [Supervised Learning and Predictive Modeling](#supervised-learning-and-predictive-modeling)
  - [Donor Retention and Attrition Modeling](#donor-retention-and-attrition-modeling)
  - [Donor Outreach and Causal Analysis](#donor-outreach-and-causal-analysis)
  - [Individual Business Recommendations](#individual-business-recommendations)
  - [Group Collaboration and Contributions](#group-collaboration-and-contributions)
  - [Final Presentation](#final-presentation)
- [Business Value of the Solution](#business-value-of-the-solution)
- [Difficulties and Challenges Encountered](#difficulties-and-challenges-encountered)
- [Lessons Learned and Key Takeaways](#lessons-learned-and-key-takeaways)

## Business Problem and Project Objectives

In July 2025, PBS Utah lost approximately $2.2 million in annual federal funding, creating a significant revenue shortfall and increasing the importance of individual donor contributions.

One of the main challenges PBS Utah faces is determining which donors its gift officers should contact. With a large donor population and limited fundraising resources, contacting every potential donor is not realistic.

The objective of our project was to develop a data-driven approach that PBS Utah could use to identify potential major donors, prioritize outreach, and make more informed fundraising decisions. For this project, we defined our target giving band as donors contributing between $1,200 and $25,000 annually.

Our main objectives were to:

- Understand historical giving patterns and donor behavior.
- Identify donors with the greatest potential to become major donors.
- Evaluate different methods of predicting future contributions.
- Determine which donors are most likely to respond to targeted outreach.
- Recommend a process for allocating fundraising resources more effectively.

## Analytical Methodology and Proposed Solution

### Exploratory Data Analysis

Our group began by exploring the simulated historical donor data to understand the donor population, changes in giving behavior, and what differentiated major donors from lower-level donors.

We defined a "band crosser" as an individual who contributed less than $1,200 in one fiscal year and increased their annual giving to between $1,200 and $25,000 the following fiscal year. Annual giving amounts included both direct donations and soft credits.

Some of the main questions we explored included:

- How is the donor population distributed across different giving levels?
- What historical giving patterns do major donors have in common?
- Are there identifiable segments within the donor population?
- How often do donors enter, remain in, or leave the target giving band?
- Which historical variables are most useful in predicting future contributions?
- Are there potential issues with multicollinearity, data leakage, or overfitting?

Within the simulated FY2026 data, only 127 of 38,350 donors fell within the target giving band, representing approximately 0.33% of the donor population. Historically, only 1 in 819 donors contributing below $1,200 crossed into the band the following year.

However, approximately 52% of target band donors between FY2022 and FY2026 had contributed less than $1,200 the previous year. Although band crossing was uncommon, this suggested that existing lower-level donors could represent an important fundraising opportunity.

These findings helped us narrow the scope of our project and establish the foundation for our predictive modeling.

### Model 1: Donor Prediction Using Logistic Regression

Our first model focused on identifying donors who were most likely to cross into the target giving band without targeted outreach.

Across 15 test years, we identified 438 band-crossing instances among individuals who were not contacted in the simulated outreach experiment. We wanted to determine how many of these crossers could have been identified in advance using historical donor information.

We compared three approaches: random selection, simple sorting, and logistic regression.

#### Random Selection

Our first approach involved randomly selecting 150 eligible donors each fiscal year without considering their historical giving behavior. This served as a baseline for measuring the value of incorporating historical donor information.

Random selection identified only 3 of the 438 band crossers across the 15 test years.

#### Simple Sorting Method

Our second approach, which we referred to as the hand rule, ranked eligible donors contributing below $1,200 using three variables in the following order:

1. Previous fiscal year's total giving, ranked from highest to lowest.
2. Whether the donor had ever contributed $1,200 or more in a previous fiscal year, ranked as yes before no.
3. Current fiscal year's total giving, ranked from highest to lowest.

The second variable was a binary indicator rather than a count of how many years the donor had contributed above $1,200.

We wanted to determine how effective a simple ranking method could be before recommending a more complex model. This approach would also be relatively easy for PBS Utah to implement using its own donor records.

The simple sorting method identified 261 of the 438 band crossers.

#### Logistic Regression

Our third approach used logistic regression to estimate each eligible donor's probability of crossing into the target giving band the following fiscal year.

Logistic regression was appropriate because our dependent variable was binary. A donor either crossed into the target band or did not. The model allowed us to evaluate multiple historical donor characteristics and rank individuals based on their predicted probabilities.

Important modeling considerations included:

- Selecting relevant historical predictor variables.
- Removing variables that could introduce data leakage.
- Considering multicollinearity between historical giving variables.
- Accounting for significant class imbalance during model evaluation.
- Comparing performance against simpler baseline methods.

Because gift officer capacity is limited, we were more interested in how well the model ranked donors than how accurately it classified the entire population.

#### Model Performance and Evaluation

Each approach was evaluated by selecting 150 eligible donors per fiscal year across the same 15 test years.

| Selection Method | Band Crossers Identified | Total Crossers | Capture Rate |
|---|---:|---:|---:|
| Random Selection | 3 | 438 | 0.7% |
| Simple Sorting | 261 | 438 | 59.6% |
| Logistic Regression | 272 | 438 | 62.1% |

We also evaluated the simple sorting method and logistic regression using cross-validated ROC-AUC and PR-AUC.

| Evaluation Metric | Simple Sorting | Logistic Regression |
|---|---:|---:|
| ROC-AUC | 0.918 | 0.928 |
| PR-AUC | 0.150 | 0.198 |

PR-AUC was particularly useful because of the significant class imbalance and relatively small number of band crossers.

Although logistic regression performed best, it identified only 11 additional band crossers compared to simple sorting across the 15 test years, representing an improvement of approximately 2.5 percentage points in capture rate.

We also found that the previous fiscal year's total giving alone produced an ROC-AUC of approximately 0.92, demonstrating how informative historical giving amounts were within the simulated data.

#### Business Interpretation of Model 1

What surprised our group was how well the simple sorting method performed compared to logistic regression. Although the statistical model produced better results, the relatively small improvement raised questions about whether the additional complexity was justified.

More importantly, neither method told us whether contacting a donor would actually influence their giving behavior. Many of the highest-ranked donors may increase their contributions regardless of whether they receive outreach.

This led us to reconsider the original focus of our project. Rather than simply identifying who is most likely to become a major donor, we wanted to determine which donors would be more likely to become major donors because they were contacted.

### Model 2: Donor Outreach Using Uplift Modeling

Our second model focused on estimating the incremental impact of donor outreach and determining which donors PBS Utah should contact to make the best use of its limited gift officer capacity.

#### Predictive Modeling vs. Uplift Modeling

Model 1 predicts who is likely to cross into the target giving band, while Model 2 estimates how contacting a donor changes their likelihood of crossing.

Consider two hypothetical donors:

- Donor A is likely to become a major donor regardless of whether they receive outreach.
- Donor B is unlikely to become a major donor independently but is considerably more likely to do so if contacted.

Model 1 may rank Donor A higher because they have a greater overall likelihood of crossing. However, contacting Donor B may be a better use of gift officer time because the outreach itself is more likely to change the outcome.

#### Selection Bias in Donor Solicitation

One of the difficulties with evaluating historical outreach was that contact selection within the simulated solicitation data was not necessarily random.

In an actual fundraising environment, gift officers may already prioritize individuals with stronger giving histories or a greater likelihood of increasing their contributions. As a result, differences between contacted and non-contacted donors cannot necessarily be attributed to outreach alone.

We needed a way to separate the impact of outreach from a donor's existing likelihood of giving. This led us to explore a randomized controlled experiment.

#### Experimental Design

Our group used simulated solicitation data to demonstrate how PBS Utah could conduct an outreach experiment. The simulated experiment consisted of 1,500 potential band crossers randomly assigned to treatment and control groups.

The proposed process was as follows:

1. Generate a shortlist of potential band crossers.
2. Randomly assign donors to treatment and control groups.
3. Contact donors assigned to the treatment group.
4. Hold out donors assigned to the control group from the targeted outreach.
5. Observe annual giving behavior during the following fiscal year.
6. Compare band-crossing rates between both groups.

Random assignment reduces selection bias by creating groups that are comparable in expectation, allowing PBS Utah to better estimate the impact of outreach.

When preparing the modeling population, we excluded existing band donors, donors above the target band, lapsed donors, and first-time givers. We also removed variables containing information unavailable at the time of prediction to prevent data leakage.

#### Experimental Results

The results of our simulated outreach experiment are summarized below.

| Experimental Group | Total Donors | Band Crossers | Crossing Rate |
|---|---:|---:|---:|
| Treatment Group - Contacted | 1,128 | 85 | 7.5% |
| Control Group - Not Contacted | 372 | 8 | 2.2% |
| Total | 1,500 | 93 | 6.2% |

Based on the underlying donor counts, contacted donors in the simulated experiment were approximately 3.5 times as likely to cross into the target giving band, with an estimated uplift of 5.4 percentage points.

These results demonstrate how PBS Utah could measure outreach effectiveness through a controlled comparison rather than relying solely on historical correlations. They do not establish that actual PBS Utah donors would respond in the same way.

#### Ranking Donors by Estimated Uplift

The uplift modeling approach estimates two probabilities for each eligible donor:

- Probability of crossing into the target band with outreach.
- Probability of crossing into the target band without outreach.

**Estimated Uplift = Probability With Outreach - Probability Without Outreach**

Donors are then ranked based on the estimated difference between these probabilities.

The following hypothetical example illustrates how this ranking works.

| Donor | Without Outreach | With Outreach | Estimated Uplift |
|---|---:|---:|---:|
| Donor 1 | 10% | 50% | +40 percentage points |
| Donor 2 | 25% | 55% | +30 percentage points |
| Donor 3 | 5% | 20% | +15 percentage points |
| Donor 4 | 60% | 65% | +5 percentage points |
| Donor 5 | 1% | 2% | +1 percentage point |

Although Donor 4 has the highest overall probability of crossing into the target band, Donors 1 and 2 represent better outreach opportunities because contacting them is expected to have a greater influence on their giving behavior.

#### Uplift Across Donor Giving Levels

We also wanted to determine whether the effectiveness of outreach differed depending on a donor's current annual giving level.

| Annual Giving Segment | Contacted Crossing Rate | Control Crossing Rate | Estimated Uplift |
|---|---:|---:|---:|
| $600 - $1,199 | 28.3% | 8.8% | +19.5 percentage points |
| $250 - $599 | 6.3% | 2.2% | +4.1 percentage points |
| $1 - $249 | 0.9% | 0.0% | +0.9 percentage points |

The $600 to $1,199 donor segment demonstrated the strongest estimated response within the simulated experiment. The estimated effects for lower giving segments were considerably smaller and less statistically conclusive.

This suggested that donors already approaching the $1,200 threshold would be a reasonable segment for PBS Utah to test first.

#### Business Interpretation of Model 2

Based on our findings, our group recommends that PBS Utah initially test targeted outreach among donors contributing between $600 and $1,199 annually.

Rather than ranking individuals solely on their likelihood of becoming major donors, we recommend developing an approach that estimates how much outreach is likely to influence their giving behavior.

Because our analysis used simulated data, PBS Utah would need to conduct its own randomized outreach experiment and use actual solicitation outcomes to develop and validate an uplift model before relying on it for fundraising decisions.

### Outreach Optimization and Determining the Optimal Threshold

After ranking donors based on estimated uplift, the next question was how many donors PBS Utah should contact.

By starting at the top of the ranked list, gift officers could focus on donors with the greatest estimated responsiveness. As they move further down the list, the expected incremental benefit of additional contacts decreases when donors are ranked by positive uplift. This is an example of diminishing marginal returns.

When determining an appropriate outreach threshold, PBS Utah should consider:

- Each donor's estimated responsiveness to outreach.
- Expected increases in annual contributions.
- Time and cost associated with contacting donors.
- Available gift officer capacity.
- Incremental fundraising value generated by additional outreach.

The goal is not necessarily to contact as many donors as possible, but to generate the greatest return on the resources available.

Because our analysis was simulated, we did not establish a definitive cutoff for PBS Utah. Instead, we recommend using actual fundraising costs, gift officer capacity, and estimated outreach benefits to determine an appropriate threshold and reevaluate it each fiscal year.

## Individual Contributions

Throughout the semester, I spent a considerable amount of time conducting my own exploratory data analysis, developing statistical and machine learning models, and exploring ways PBS Utah could improve its fundraising efforts. Most of my individual work was completed using R, RStudio, and Quarto.

While our group's primary objective was major donor prediction, I also explored donor segmentation, retention, future donation probability, and outreach effectiveness. This gave me a better understanding of the donor population and allowed me to bring additional findings and perspectives to our group discussions.

### Data Preparation and Exploratory Data Analysis

I began by working with the nine cleaned, simulated datasets provided by the MSBA program to understand how they related to one another and which information could be useful for predicting future donor behavior.

My initial analysis involved combining historical and current giving records, exploring donor characteristics, and developing donor-level features.

Some of the main areas I explored included:

- Historical donation amounts and annual giving distributions.
- Donor retention, giving frequency, and recency.
- Historical major donor trends.
- Differences between direct donations and soft credits.
- Changes in annual giving behavior.
- Legacy donor identification and payment records.
- Relationships between donor characteristics and future contributions.
- Missing values, multicollinearity, and potential data leakage.

I also created features based on recency, frequency, and monetary giving characteristics. For much of my predictive modeling, I used historical information through FY2025 and reserved FY2026 for out-of-sample evaluation.

### Unsupervised Learning and Donor Segmentation

For my unsupervised learning analysis, I used K-means clustering to determine whether the simulated donor population could be separated into meaningful groups based on historical giving behavior.

I examined the distributions of donor characteristics, prepared variables for clustering, and used the Elbow Method to help determine an appropriate number of clusters. I ultimately selected four clusters based on the results and how easily each group could be interpreted from a business perspective.

I then evaluated the subsequent donation activity of each segment in FY2026.

| Donor Segment | FY2026 Donation Rate |
|---|---:|
| Recently Active Donors | 62.29% |
| Loyal Established Donors | 33.87% |
| Lapsed Small Donors | 3.59% |
| Lapsed Repeat Donors | 3.39% |

One of the more interesting findings was the difference in donation rates between recently active and lapsed donors. Recently active donors were considerably more likely to contribute again, while both lapsed donor segments had donation rates below 4%.

This helped me recognize the importance of giving recency and how different donor segments may benefit from different engagement strategies.

### Supervised Learning and Predictive Modeling

For my supervised learning analysis, I developed logistic regression and random forest models to predict whether individuals would contribute during a future fiscal year.

My modeling process included:

- Feature engineering and historical predictor selection.
- Preparing training, validation, and testing datasets.
- Developing logistic regression and random forest models.
- Evaluating random forest feature importance.
- Using time-aware model validation.
- Comparing models using ROC-AUC and Brier scores.
- Ranking donors based on predicted donation probabilities.
- Investigating potential data leakage and unusually high model performance.

My initial FY2026 model evaluation produced the following results.

| Model | ROC-AUC | Brier Score |
|---|---:|---:|
| Constant Probability Benchmark | 0.5000 | 0.1696 |
| Logistic Regression | 0.9226 | 0.0688 |
| Random Forest | 0.9240 | 0.0591 |

Although both models performed well, I was skeptical of the high AUC scores and wanted to understand what was driving the results.

I found that giving recency alone produced an AUC of 0.9124, nearly as high as my original random forest model. Approximately 75–78% of donors who contributed during the previous fiscal year donated again, compared to approximately 3% of donors who had skipped at least one year.

Although I did not confirm data leakage, much of the original models' predictive ability came from distinguishing recently active donors from long-inactive donors.

I realized that achieving a high AUC did not necessarily mean I had developed a model that would provide substantial business value. This led me to narrow my analysis to a more specific donor retention problem.

### Donor Retention and Attrition Modeling

Following my initial predictive analysis, I focused specifically on donors who had contributed during the previous fiscal year. I wanted to determine whether historical giving characteristics could help identify existing donors at risk of not contributing again.

I developed logistic regression and random forest retention models and used expanding-window validation to maintain the chronological order of the historical data.

| Validation Year | Logistic Regression AUC | Random Forest AUC |
|---|---:|---:|
| FY2023 | 0.6705 | 0.7102 |
| FY2024 | 0.6758 | 0.7090 |
| FY2025 | 0.6722 | 0.7089 |

Random forest consistently outperformed logistic regression across the three validation years. When evaluated against simulated FY2026 giving behavior, the random forest retention model achieved an AUC of 0.7205 and a Brier score of 0.1444.

To evaluate its potential business value, I ranked donors based on their estimated risk of not returning and examined the highest-risk 20%.

| FY2026 Donor Retention Metric | Result |
|---|---:|
| Overall Non-Return Rate | 20.78% |
| Non-Return Rate Among Highest-Risk 20% | 46.45% |
| Total Non-Returning Donors Captured | 44.71% |

The model identified nearly 45% of all non-returning donors by focusing on only 20% of the evaluated population.

However, ranking donors by their lowest historical average giving captured 44.28% of non-returning donors, compared to 44.71% using random forest.

I found this particularly interesting because it was similar to what our group observed when comparing logistic regression against simple sorting for major donor prediction. In both cases, a relatively simple method provided comparable results with less complexity.

### Donor Outreach and Causal Analysis

Another area I spent a considerable amount of time exploring was whether donor outreach increased contributions or whether the individuals selected for outreach were already more likely to give.

My individual analysis included:

- Comparing contacted and holdout donor groups.
- Evaluating historical contact assignment and pre-contact giving behavior.
- Comparing historical giving trends across gift officer portfolios.
- Evaluating cultivation program adoption.
- Conducting exploratory difference-in-differences analysis.
- Testing pre-treatment trends using placebo difference-in-differences.
- Evaluating adjusted giving differences and statistical significance.
- Assessing whether the available data were sufficient for uplift modeling.

During my difference-in-differences analysis, I identified differences in historical giving trends between portfolios before cultivation program adoption. This raised concerns about the parallel trends assumption and limited my ability to interpret subsequent giving differences as causal.

I also conducted an adjusted comparison of annual giving between contacted and holdout donors within the simulated data.

| Statistical Measure | Result |
|---|---:|
| Adjusted Annual Giving Difference | +$6.18 |
| 95% Confidence Interval | -$5.10 to $17.45 |
| P-Value | 0.2827 |

Although contacted donors contributed slightly more on average, the difference was not statistically significant. I could not confidently conclude that outreach directly increased annual contributions.

While this was not necessarily the result I had hoped for, it helped me understand the importance of experimental design and the limitations of observational data when attempting to measure causality.

These findings also helped me understand why our group's final recommendation focused on randomized treatment and control groups and more reliable solicitation data.

### Individual Business Recommendations

Based on my individual analysis, I developed several recommendations that I believed PBS Utah could explore using its own donor data:

- Prioritize donor retention and maintain relationships with recently active donors.
- Use historical giving characteristics and predictive risk scores to identify donors at risk of not returning.
- Develop different engagement strategies based on donor segments.
- Evaluate simpler analytical methods before investing resources into more complex models.
- Improve the collection and tracking of donor solicitation data.
- Conduct randomized outreach experiments to measure the effectiveness of gift officer activity.
- Regularly evaluate fundraising strategies as additional data become available.

Throughout my analysis, I tried to consider whether my findings could provide meaningful business value rather than focusing exclusively on model performance.

### Group Collaboration and Contributions

In addition to my individual modeling work, I worked closely with my group throughout the semester. Each of us explored different areas of the data and brought different ideas, technical skills, and perspectives to the project.

I spent a significant amount of time working independently between group meetings so that I could bring my own findings, questions, and potential solutions to our discussions.

Some of my contributions to the group included:

- Sharing findings from my individual exploratory data analysis and modeling.
- Discussing historical giving patterns, donor segmentation, and potential predictor variables.
- Exploring alternative statistical and machine learning methods.
- Participating in discussions about data leakage, selection bias, and model reliability.
- Providing input on the business implications of our findings.
- Contributing to discussions about donor prioritization, uplift modeling, and experimental design.
- Reviewing and providing feedback on our group's findings and recommendations.
- Helping prepare our final presentation and communicate our proposed solution.

I also made an effort to listen to my group members and understand the reasoning behind their approaches. There were several times when another group member's findings encouraged me to reconsider my own assumptions or explore the problem differently.

Not every method I explored individually became part of our final solution, but those efforts helped us compare alternatives, identify limitations, and collectively determine which approaches made the most sense.

One of the things I appreciated most about our group was our willingness to provide constructive feedback and build upon one another's work. Our final solution was a result of everyone's contributions rather than any one individual's analysis.

### Final Presentation

I contributed to both the preparation and delivery of our group's final presentation. We worked together to organize our findings, determine which results were most important, and explain our analytical approach in a way that would be meaningful to PBS Utah.

I spent time preparing my portions of the presentation, reviewing our modeling results, understanding the reasoning behind our recommendations, and practicing how to explain the more technical aspects of our work.

Our group shared responsibility for communicating the overall solution, and I wanted to ensure that my portions complemented the work of my other group members.

Overall, I am proud of the time and effort I contributed to both my individual analysis and our group project. I was able to apply many of the analytical methods I learned throughout the MSBA program while also learning from the approaches taken by my group members.

## Business Value of the Solution

The primary business value of our project is providing PBS Utah with a more structured approach to donor prediction, targeted outreach, and fundraising resource allocation.

Following the loss of approximately $2.2 million in annual federal funding, it is increasingly important for PBS Utah to identify opportunities to increase individual contributions while making effective use of its existing resources.

By incorporating validated uplift modeling into its fundraising strategy, PBS Utah could prioritize donors based on their estimated responsiveness to outreach rather than their likelihood of giving alone.

### Potential Business Benefits

- More effective allocation of limited gift officer time and fundraising resources.
- Improved identification and prioritization of potential major donors.
- Reduced time spent contacting donors who are unlikely to respond or are likely to increase their giving independently.
- Greater understanding of which donor segments respond most effectively to outreach.
- Improved measurement of fundraising performance and return on outreach efforts.
- A repeatable analytical process that can improve as additional data become available.

### Recommended Annual Fundraising Process

Rather than recommending a one-time predictive model, our group developed a process that PBS Utah could incorporate into its annual fundraising operations.

1. Update actual historical donor and solicitation data.
2. Identify eligible donors with the potential to cross into the target giving band.
3. Initially prioritize promising donor segments and develop a ranked list.
4. Determine an appropriate outreach threshold based on gift officer capacity and expected fundraising value.
5. Randomly assign selected donors to treatment and control groups.
6. Conduct targeted outreach to the treatment group.
7. Compare giving outcomes between both groups the following fiscal year.
8. Use the results to develop, validate, and refine the uplift model for future outreach decisions.

We recommend initially testing donors contributing between $600 and $1,199 annually, as this segment demonstrated the strongest estimated response within our simulated experiment.

Collecting actual solicitation and donation outcomes would allow PBS Utah to determine whether its outreach efforts generate additional contributions and whether those contributions justify the associated costs.

It would also be important to distinguish direct donations from soft credits when evaluating financial performance. An increase in credited giving or band-crossing rates does not necessarily represent an equivalent increase in actual fundraising revenue.

### Long-Term Business Impact

Although our project alone cannot resolve PBS Utah's entire funding shortfall, it provides a starting point for improving its fundraising strategy through business analytics.

The long-term value of our recommendation is establishing a process that helps PBS Utah evaluate its outreach efforts and make better fundraising decisions each year.

Because all project data were simulated, the actual financial impact remains uncertain. Our findings should be used as a starting point for further analysis and experimentation rather than a guaranteed prediction of fundraising outcomes.

## Difficulties and Challenges Encountered

Throughout the semester, there were several points where I needed to reconsider my approach, revisit earlier analyses, and spend additional time understanding my results.

### Understanding and Preparing the Data

One of the first challenges was familiarizing myself with the nine simulated datasets and understanding how they related to one another.

The simulated donor records spanned several decades and included legacy payment records, more recent donations, soft credits, and solicitation information. Understanding the differences between these sources, aggregating contributions, and creating meaningful donor-level variables took time.

I quickly realized that understanding the data was just as important as knowing which modeling techniques to use.

### Model Reliability and Potential Data Leakage

When my initial logistic regression and random forest models achieved AUC scores above 0.92, I questioned whether the results were too good to be true.

After reviewing my predictor variables and investigating potential data leakage, I found that giving recency explained much of the original model performance. This led me to focus specifically on retention among recently active donors.

Although my revised models produced lower AUC scores, I felt more confident that they addressed a meaningful business problem.

### Class Imbalance

Another challenge our group encountered was the significant class imbalance associated with predicting band crossers. Given how few donors crossed into the target band, traditional classification accuracy would not have been particularly useful.

We instead focused on ROC-AUC, PR-AUC, and the number of observed band crossers identified within a ranked donor list. These metrics were more relevant to the business problem because gift officers would only have the capacity to contact a limited number of donors.

### Selection Bias and Measuring Outreach Effectiveness

Determining whether outreach influenced donor behavior was one of the most difficult parts of my analysis.

Although I explored difference-in-differences and adjusted comparisons between contacted and holdout donors, the available simulated solicitation data made it difficult to separate the impact of outreach from existing differences between donors.

My analysis did not provide sufficient evidence to establish a causal relationship. This was one of the reasons I supported our group's recommendation to use randomized treatment and control groups and collect actual solicitation outcomes.

### Balancing Model Complexity and Business Value

Both my individual retention analysis and our group's major donor prediction analysis demonstrated that simpler methods could perform nearly as well as more complex models.

This challenged me to think beyond statistical performance and consider whether the additional complexity was worth the resources required to implement and maintain a model.

For an organization such as PBS Utah, a method that gift officers can easily understand and use may be more valuable than a complex model that provides only a small improvement.

### Working Through Different Analytical Approaches as a Group

Another challenge was narrowing down the direction of our project. Each group member explored different areas of the data, and there were several possible approaches we could have taken.

Although I spent a considerable amount of time exploring my own ideas, I also needed to remain open to the findings and suggestions of my group members.

We discussed different approaches, evaluated their strengths and limitations, and collectively determined which findings were most relevant to the business problem. Not everything we explored became part of our final solution, but those efforts helped us develop a more practical recommendation.

## Lessons Learned and Key Takeaways

This capstone project was one of the most valuable experiences throughout my MSBA program. It gave me the opportunity to apply concepts from several previous courses to a real organizational business problem using simulated data.

Unlike most classroom assignments, there was no clear answer or specific modeling approach to follow. We had to determine which questions were worth answering and how our findings could potentially help PBS Utah.

### Understanding the Business Problem

One of my biggest takeaways was the importance of understanding the business problem before developing a model.

At the beginning of the semester, I was primarily focused on predicting future donor behavior. As the project progressed, I realized that predicting who would become a major donor was only part of what PBS Utah needed.

The more important question was determining which donors were worth contacting. This distinction changed the direction of our project and taught me the importance of revisiting the original business objective throughout the analytical process.

### Model Performance and Business Value

Something that surprised me was how well simpler analytical methods performed compared to more complex models.

Before this project, I often focused on evaluation metrics when determining which model was best. I now have a better understanding of why interpretability, implementation costs, available resources, and the improvement over simpler alternatives also need to be considered.

A more complex model is not always worth implementing if a simpler method can accomplish nearly the same thing.

### Questioning My Own Results

I also learned the importance of questioning my own results, even when they appear promising.

Investigating the high AUC scores of my initial predictive models helped me develop a more meaningful approach to donor retention. My outreach analysis also taught me to recognize when the available evidence was insufficient to support a causal conclusion.

Not every analysis needs to produce a successful model or statistically significant result to be valuable. Understanding why an approach does not work can be just as useful as finding one that does.

### Working with and Learning from Others

I really enjoyed working with my group throughout the semester. Although I put a considerable amount of time into my individual work, I also learned a lot from listening to my group members and understanding how they approached the same problem.

Each of us brought different ideas and analytical strengths to the project. I appreciated our ability to provide feedback, challenge assumptions, and work through different approaches together.

I believe our final recommendation was stronger because we were willing to listen to one another and incorporate different perspectives.

### Communicating Technical Findings

This project gave me more experience communicating technical information to a business audience.

There is a difference between understanding how a statistical model works and being able to explain why someone should care about its results. Preparing for our final presentation challenged me to communicate technical concepts in a way that connected directly to fundraising decisions.

This is a skill I hope to continue developing throughout my professional career.

### Applying What I Learned to My Career

As someone working professionally in procurement and supply chain management, I see many similarities between the analytical process used in this project and the business problems I encounter in my career.

Although donor prediction is different from procurement, both involve understanding historical data, identifying patterns, evaluating risk, prioritizing limited resources, and making decisions supported by quantitative evidence.

This project allowed me to bring together many of the concepts I learned throughout my MSBA program, including exploratory data analysis, statistical modeling, machine learning, causal analysis, business strategy, and data-driven decision-making.

Looking back on the semester, I am proud of the work I put into my individual analysis and what our group was able to accomplish together. I learned a lot from the challenges we encountered, the different approaches we explored, and the feedback we received from one another.

Overall, this project reinforced my interest in business analytics and the value of using data to solve organizational problems. I look forward to continuing to develop these skills and applying them throughout my professional career.
