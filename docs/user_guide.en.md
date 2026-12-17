# JBG Machine Learning

The program trains machine learning models that sort the rows of a table
into classes. It learns from rows that already have a class and can then
suggest a class for rows that lack one. Data come either from a table in SQL
Server, or from a CSV file or an Excel workbook (.xlsx).

When training, the program compares several algorithms and combinations of
preprocessing, evaluates them on data kept out of the training and saves the
best model. The model can then be used for prediction, that is, to classify
new rows.

## The work order

The tabs follow the work order from left to right:

1. **Projects**: create or open a project.
2. **Dataset**: add data, set the column roles and validate.
3. **Configuration**: choose the machine learning settings.
4. **Training**: start a training run and follow it.
5. **Results**: review how good the model turned out.
6. **Models**: choose the model to use.
7. **Prediction**: classify rows without a class.

The line below the title shows the current work: the open project, the
active training dataset, the configuration chosen for runs and the chosen
model. The program opens on the Overview tab, and the title "JBG Machine Learning" leads there.
Choose the language under the Settings tab at the far right.

Buttons that perform an action are green when they can be used and red,
dimmed, while there is nothing to do yet, for example **Save** before
anything has changed. Hold the pointer over a red button to see why. Orange
buttons can be used but cannot be undone, such as **Delete**. On long
pages, the page's main button is at both the top and the bottom. Long lists in
the left panel show seven rows at a time (Run History ten), the latest first,
with **Previous** and **Next** at the bottom right.

A view with data, configuration settings or results has an **Export**
button below its tables, on the right. The lists of the left panel are not
exported. Every export starts with an Information table: the project, the
dataset used and, for results, the run, the configuration with its version,
the winning pipeline and the final pipeline with all its parameters (older runs
may lack them). The dataset's name is in the file name too. The button
gives the view's tables with all rows, also those shown a page at a time, in the format chosen
under Settings: Excel with a sheet per table, or CSV with the tables one after
another under their titles (semicolons and decimal commas, as Swedish Excel
reads them). The Dark Numbers view gives the whole calculation: settings,
estimates, growth, the calculation table and the confusion matrices.

## Overview

At the top, all your projects: training runs, rows processed, models
compared and models in use, each with how many are in the open project; runs
per week (succeeded and failed) and rows processed per project, with the open
project highlighted. Rows processed and models compared are recorded when a
run finishes; older runs that lack them count as zero.

Below, the open project: the active training dataset, the chosen
configuration, the latest runs and the project's models, each linking to the
tab where it is changed; model quality per training run (the configuration's
metric) with the average of the last three; rows processed per week; and the
latest runs, linking to their results. **Processes and memory of recent runs**
shows each run's peak memory, peak processes and duration. Without an open
project only the top part is shown.

## Projects

All work belongs to a project. Enter a name, optionally a description, and a
source (SQL or CSV) and choose **Create project**. The source cannot be
changed afterwards. Select the project in the list and choose **Open
project** to work with it. Under **Project details** the selected project's
name and description can be changed with **Save**. The
cross by the project name in the line below the title closes the project.

**Delete the project…** deletes the project with everything in it:
datasets, configurations, runs with their results and predictions, and
models. Type the project's name to confirm; the **Delete** button turns
orange when the name is right. Tables in SQL Server are not touched.

**Prune runs** is offered for the open project. Give how many of the latest
runs to keep and how old runs may always stay (20 runs and 30 days are
suggested). A run goes only if it breaks both rules, and then goes entirely:
its log, its results and its entry in Run History. Runs that trained a model in
the Models tab stay, as do queued and running runs. **Show what would be
pruned** shows the list, and nothing goes until you choose **Prune now**.

## Dataset

A project can have several datasets. Each dataset has a role: Training,
Prediction or Mixed.

- **CSV projects**: choose a file (at most 25 MB, with a header row; the
  delimiter and the encoding, UTF-8 or the Windows-1252 that Excel saves, are
  detected automatically), enter a name and a role and choose **Upload**.
  With **Add from Excel** you choose a workbook (.xlsx) and, in the next step,
  the sheets that become datasets, each with a name and a role (for example
  one sheet for training and one for prediction). A sheet's first row is the
  header, formulas give the values Excel last computed and empty rows are
  left out. Each sheet is added as a CSV dataset. Older .xls files need to be
  saved as .xlsx.
- **SQL projects**: sign in with a user name and password or with Windows
  authentication. Choose a catalog and a role, **Show tables**, choose a
  table, enter a name and choose **Register**. The sign-in is kept only in
  the server's memory; after a server restart, sign in again.

The name is filled in with the file's name without ".csv", or the table's name
without the schema. It can be changed, and it follows the chosen file or table
until you type a name of your own.

Choose **Activate for training** on the dataset the model is to be trained
on. A training or mixed dataset can switch to the other role with **Change
role to …**; its column roles and validation are kept. Training uses only
rows with a class, and a mixed dataset can also be predicted on the
Prediction tab. Prediction datasets cannot switch role. Below the dataset are the views Preview, Profile, Classes, Column
roles and Visualisation.

In the Profile view, **Export a specification for fake data (JSON)** gives a
description of the dataset from which a generator can make similar data,
without any real row: the distribution of every column and of every class, and
the correlations between the numeric columns. Values found on fewer than 0.1 %
of the rows, or on fewer than five rows, are merged into Övrigt, numbers are given as quantiles from 0.1 to
99.9 % instead of exact minimum and maximum, and free text is described only by
its lengths. The type comes from the column roles when they are set. Large SQL
tables are described from a random sample of 100,000 rows.

**Visualisation** draws a sample of the dataset's rows in two dimensions.
Choose the method (PCA, t-SNE or MDS), the number of clusters for K-means (or
none), the rows in the sample (100 to 3000, 1000 by default, MDS at most 2000)
and how the sample is drawn: random with the same share of each class (the
default), random, or the first rows. Then choose **Draw**. The picture uses the
numeric and categorical columns from the column roles, so they must be set.
K-means groups the rows on all those columns, not on the picture, so the
clusters are the same whichever method shows them. Colour shows the class and
shape the cluster, or the other way round with **Colour shows**. Every class
value, a missing class included, gets a shape of its own. Rows without a class
are grey when colour shows the class. **Point size** makes the points larger or
smaller. Hover over a point to see the row's values, also free-text and date
columns, which are not used in the computation. The same settings give the
same picture. The picture and its settings stay when you switch views and come
back, for each dataset. **Save as PNG** below the picture saves it as an image
with a title (dataset, method and rows) and the legend, at double resolution.
**Export** next to it gives the picture's points as a table in the format chosen
under Settings: coordinates, class, cluster, outlier and the values shown on
hover, with the dataset and the settings first.

**Outliers** rings the most unusual rows in red, the share given (2 % by
default, 0.5 to 10 %). Isolation Forest measures how easily a row is split off
from the others, and Local Outlier Factor how much sparser a row's
surroundings are than its neighbours'. Both are computed on all the prepared
columns, and the outlier score shows on hover. **Lines between the clusters**
draws dashed lines where the picture's K-means clusters meet. The lines are
traced in the picture, not in the data, so with t-SNE and MDS, where the
distances are distorted, they are an illustration.

The **Rename the dataset** panel below the list gives the selected dataset a
new name with **Rename**. Only the name changes: the file or table, the column
roles and the runs stay, and the runs show the new name. The name must not
already exist in the project, whatever the case.

**Delete the dataset…** deletes the dataset with its column roles, every
version of its CSV file (corrected ones included), the training runs on it,
the models trained on it and the predictions made on it or with those
models. Configurations stay: they are not tied to a dataset.

### Column roles

The column roles belong to the training dataset and apply to every run with
it. Exactly one column must be the ID column and exactly one the class
column, and at least one column must be a feature: a numeric feature, a text
feature or a categorical feature. Ignored columns are not used.

In SQL datasets the ID column must be a whole-number column (int, bigint,
smallint or tinyint), not for example uniqueidentifier or text. Otherwise
**Treated as** shows a warning, validation fails the ID column and a run does
not start. In CSV datasets the ID column can hold anything, but it must be
filled in and unique on every row.

If a CSV dataset has no such column, the upload says so, and Column roles
offers **Add an ID column**. It adds the column JBG_RadId, numbered 1, 2, 3
and so on, first in the file, as a new version of the file. Earlier versions
are kept. JBG_RadId is then suggested as the ID column. A prediction file
without JBG_RadId gets the column when it is uploaded, numbered the same way, if
the training dataset's ID column is JBG_RadId. SQL tables are never
changed, so there the ID column must be in the table.

A date column can have the role **Date feature**. It then becomes the year
(a number), month and weekday (points on a circle, so that December lies
next to January) and a mark for a missing date. Dates are never suggested
automatically: a date column is suggested as ignored, and **Treated as**
shows that it can be a date feature. Dates must be in the format YYYY-MM-DD,
optionally with a time; in SQL tables the types date, datetime, datetime2 and
smalldatetime count. Keep in mind that the year only describes the period
the model was trained on; a new year is a value it has not seen.

At most one column can be the **Group column**, for example a person's
identity. It keeps its rows together when data is split, so that one group
is not in both training and test, but it is not used as a feature. It is
needed when the configuration keeps groups apart. Prediction datasets must
also contain the group column.

If the dataset has no saved column roles, the form is filled in with
suggestions: the first filled-in column with a different value on every row
becomes the ID column, numbers become numeric features, text with at most as
many distinct values as the categorical limit becomes categorical features
and other text text features. Empty and single-valued columns are ignored,
as are, for example, date columns in SQL tables. The class column is not
suggested: choose it in the form, or show a column's distribution on the
Classes view, and it becomes the class column in the suggestion. The
suggestion is not kept until you choose **Save column roles**.

**Categorical limit** (default 30, allowed 2–1000): text columns with at most
this many distinct values are treated as categories, other text columns as
free text. Categorical features are always categorised. The column "Treated
as" shows the outcome.

Save with **Save column roles**, then validate the dataset again with
**Validate dataset** at the bottom. Under a failed check, a line says exactly
what is wrong, for example which column is missing or how many classes the
class column has. If a check could not be completed because SQL Server or
the file returned an error, it says so, and the server's log has the details.

If the project already has a dataset with the same columns, choose it under
**Copy column roles from** and **Fill in**. The roles are filled in but not
kept until you save; columns that are missing or not numbers are pointed
out. A configuration can be used with every dataset in the project.

## Configuration

A configuration holds the machine learning settings. **Create
configuration** starts with the default settings.

A saved configuration can be downloaded as JSON, for moving it to another
project or installation. It contains the machine learning settings, not the
dataset, the prediction destination or notification addresses. A JSON file
can be checked without being saved, and then imported as a new configuration
with a name of its own in a project of the same source type. Import never replaces a configuration or starts a run.
The destination retains its own dataset roles and server defaults; the preview
reports possible incompatibilities and does not validate the data itself.
On the Configuration tab, **Export** offers the saved configuration as JSON
and the existing Excel and CSV reports. **Import** opens a JSON file, suggests
its name, and shows a validated preview with compatibility warnings before
confirmation. The new configuration opens in the normal form. Choose it for
runs explicitly when ready. Save edits before exporting or importing.

For a transfer between installations, **Configuration with dataset roles (JSON)**
optionally includes current active training column names, roles and categorical
limit (schema 2). Without registered roles it exports schema 1. These are current
roles, not historical roles associated with a saved configuration version.
Review names before sharing. Ordinary JSON remains schema 1. During import,
**Column mapping (optional)** accepts destination names for renamed columns.
The mapping checks registered roles and remaps the Dark Numbers value column;
it never changes the destination dataset. Register destination roles first.
Role or categorical-limit differences are warnings; actual data compatibility
must still be checked.

The sections come in the order the steps run: Run type, Text processing,
Feature selection, Data split, Scaling, Oversampling, Undersampling,
Dimensionality reduction, Algorithms, Decision, Evaluation, Dark Numbers
and, in SQL projects, Predictions, last Advanced. Scaling, sampling,
dimensionality reduction and the algorithm are tried together in
cross-validation. Every section is closed when the page opens; click a
section's title to open or close it. Sections that were open when you saved
stay open after saving. Less common settings are under **Advanced settings**
in each section.

**Algorithms**: the algorithms are listed in groups (linear, non-linear,
neighbours, naive Bayes, trees, ensembles, imbalanced data, robust to
mislabelling, neural networks, special), sorted by name within each group.
**select all** and **clear** act on one group. An algorithm whose framework
is not installed on the server (for example the neural networks, on a server
installed without them) is marked "not installed on this server". It cannot
be run there, and **All** takes only the installed ones.

**Feature selection**: the variables a model uses are chosen with the column
roles on the Dataset tab. A column with the role Ignored is not used. The
settings in this section are used by the feature investigation (see
Training). Quick, Standard and Extended set the size of the search, Custom
uses the values in the section.

On the left, below the list, **Pipeline** shows the steps of the open
configuration in the order they run. A green step is used, a purple one
compares several alternatives and a dashed one is not used. The steps tried
together in cross-validation are framed, with the number of combinations.
Click a step to open its section. The picture shows the saved version.

In **Data split**, choose whether groups are kept apart in cross-validation
or in the holdout split. The group column is not set here but as a column
role on the Dataset tab; the section shows which column is used. Keeping
groups apart in the holdout split needs two classes. In **Oversampling** and **Undersampling**, tick the
methods to try; with nothing ticked, no sampling is used.

**The share sliders.** Each sampling section has a slider. In Oversampling it
sets the smallest class's share of the rows after sampling, and in
Undersampling the largest class's share. The slider starts at the class's
current share in the active training dataset and moves only towards 50 %. If a
method is ticked but the slider is untouched, the configuration is not saved.
Then move the slider, untick the methods or choose **Use the standard
values**: the smallest class is raised to the next larger class's share, and
the largest class is lowered to the next smaller class's share, never past
50 %. With two classes that is balanced. The same share applies to every ticked
method that can use it. The cleaning undersampling methods (for example Tomek
Links) follow their own rules, and the run log says so, as it does when a class
has already reached its share. An older saved configuration with an
undersampling preset (at most 2, 5, 10 or 20 times the smallest class) gets
random undersampling with the matching share.

In **Dark Numbers**, the **Target class** is chosen among the classes of the
active training dataset's class column, or **All classes**. The classes are
read when the section is opened (SQL projects need a sign-in). Below the
fields is the formula of the chosen method and alpha, with the target class
and the fallback; it follows your choices at once, and alpha "Separated" can
only be chosen with the method "Linear". Last in the section, under **The value of
the Dark Numbers**, are the **Value column**, how the value is found (sum or
average, uniformly or weighted, rows to sample, sampling iterations) and the
slider **Share of the value counted** (100 % by default). Their meaning is
described under Results, in "The value of a Dark Number". **Compute a weighted
average by stratifying over** chooses a categorical or group column of the
dataset, such as a fund (with **Pass on metadata**, also a column the model
does not use). Empty, the default, means no stratification. It is described
under Results, in "Dark Numbers per category".

- The **All** box in a list ticks every choice. It is also ticked when the
  last choice is ticked, and it is unticked when a choice is unticked.
- **Save configuration** creates a new version; earlier versions are kept. A
  new configuration is version 0, so the first change makes version 1. The list
  shows the last created or changed configuration first.
- The **Rename the configuration** panel below the list gives the selected
  configuration a new name without creating a new version. The runs made with
  it show the new name, and it moves to the top of the list. Models keep the
  name they were given when they were trained.
- The **Copy to another project** panel makes the latest settings a new
  configuration in another of your projects with the same source (CSV or SQL),
  with a history of its own. The original is not changed.
- **Choose for runs** makes the configuration the one used for training.
  It is red when the configuration is already chosen.
- **Delete the configuration…** deletes it with every version, the training
  runs made with it, their models and the predictions made with those
  models (see Deleting below).
- CSV runs only train. New configurations in CSV projects therefore have
  "Predict unlabelled rows" unticked.

## Training

The list **To do before you add a new run** shows whether everything the
next run needs is there (it does not concern a run already in progress): an
active training dataset with column roles, a chosen configuration that trains
a model and, for SQL, a sign-in. Some points are shown only when they apply:
in CSV projects that the configuration only trains, a group column when the
configuration keeps groups apart, and that every chosen algorithm is
installed on the server. The last point, that the dataset is validated, only
warns: a run can start without it. For a point that is not met, **Put
right** leads to where it is fixed. **Start training** starts the run with the active dataset
and the chosen configuration.

While a run of the project is queued or running, **Start training** and
**Investigate features** (and **Start prediction** on the Prediction tab)
are unavailable until it has finished.

Runs in other projects can be started meanwhile. The server runs them in
turn, oldest first, whatever their project. The panel **All my runs** shows
your latest runs in every project, how many are running and queued on the
server, and for a queued run its place in the queue. Other users' runs are
only counted, never named. Clicking a run in another project opens that
project and the run. An SQL run waiting for a sign-in to SQL Server shows as
**Waiting for SQL sign-in** and starts only after the sign-in on the Dataset
tab.

A finished run can be deleted with **Delete the run…** (also on the
Prediction and Results tabs).

**Investigate features** starts a feature investigation with the same
dataset and configuration. It searches the training part for a smaller set of
variables that predicts as well as or better than all of them, using nested
cross-validation, and saves no model. With more than two classes, the Dark
Numbers target class (or else the smallest class) is investigated against the
other classes. The investigation cannot keep groups apart yet, so it is not
offered for a dataset with a group column. When it has finished, the run
shows the recommendation: how many variables, and the MCC with them and with
every variable.

The progress updates itself. Below the main bar, a thinner bar shows the step
under way: how many algorithm combinations are done while the models are
trained and compared, for example "12 of 40", and later the steps of feature
importance, Dark Numbers and a feature investigation. For Dark Numbers' correction
factor it says which estimate the bar belongs to and what its count is made of,
for example "Correction factor, class Yes, Final model (estimate 2 of 6): folds
done 5 of 16 (4 folds × 4 repetitions)". The bar starts again for each model
and target class, and the repetitions run at the same time as the folds.
After the comparison the bar shows the final training of the winning pipeline. With
a parameter search the bar moves with the time against an estimate, for example
"2 min of about 4 min", and waits just before the end until the search is done.
The estimate grows if the search takes longer. Without an estimate it shows
the time so far, for example "12 min so far", and says whether it is an
ordinary training or a parameter search. A parameter search runs on several
processes at once, like the cross-validation. If memory runs short it starts
over with fewer processes and says so. The run continues even if you
close the browser, and it can be stopped with **Cancel the run**. **Show log** shows
the run's log.

**Cancel the run** asks the run to stop: it stops after the step it is
working on, such as the algorithm combination being tried. A long step can
take a while. Once you have cancelled, **Stop now** attempts to end the run
and its observed helper processes. The step in progress is lost. If known
processes cannot be ended, cleanup remains incomplete and the dispatcher
keeps their slot occupied. If the run's worker ends unexpectedly, the server
attempts to clean up its observed helpers and marks the run interrupted,
otherwise the heartbeat timeout marks a stale run interrupted after five
minutes. Restarting the web server itself does not intentionally stop a
running worker.

If the configuration also predicts rows without a class but the training
dataset has no such rows, the run only trains and skips the prediction; the
log says so.

When the run has finished, the evaluation on the holdout data, the
confusion matrix and the most important features are shown. Before that, **The pipeline as it runs** shows the run's pipeline (its
configuration version), with the steps that are done ticked and the steps under
way framed, without reloading the page. **Processes and memory** draws how many processes the run uses (the worker and
the processes it starts) and how much memory they take, sampled every five
seconds. Memory is the sum of the processes' private memory, as the Windows
Task Manager shows it in its Memory column, so memory the processes share is
not counted more than once.

## Results

The project's finished training runs. For a selected run there are the
views Overview, Model comparison, Mispredictions, Feature importance and
Dark Numbers. Class names and row values are shown only to the person who
started the run. Older runs may lack some details.

A finished **feature investigation** shows its recommendation: the
recommended variables and those left out, and the MCC with them and with
every variable (nested cross-validation on the training part). **Use the
recommendation** opens the dataset's column roles with the left-out columns
set to Ignored (a date column only if all its parts were left out); nothing
is saved until **Save column roles**. It cannot be used if the column roles
have changed since the investigation, or if the recommendation keeps every
variable.

**Dark Numbers** shows, when the configuration estimates Dark Numbers, the
estimated share of hidden cases for each target class. Four estimates are
made: with the final model and with the cross-trained model on all data, a
combined one, and with the cross-trained model on the test data. They are
shown sorted from the lowest to the highest, each labelled with its model
variant, and together form an interval with subintervals. Below are the
calculations and the confusion matrices.

The Dark Number is an estimate, not a statistically proven share. It rests on
the model's errors and on assumptions that cannot be tested with the data at
hand. Use it to compare orders of magnitude and to follow changes over time,
not as an exact count. The view says so too.

**Not yet discovered is also hidden.** A case is a known case only once it has
been discovered, and discovery takes time. A recent payment that will be found
to be wrong later is still a row of another class in the data, so the Dark
Number counts it as hidden together with the cases that will never be found.
If the training data include recent periods, the estimate therefore mixes
truly hidden cases with cases still on their way. Neither is wrong, but they
mean different things. Use data old enough for discovery (for instance
periods ending some months before the data were taken out, with the delay
measured from payment to claim), or read the result with this in mind, and
say which periods the data cover when comparing over time.

An estimate can be **Undefined**. That happens when the part of the data it
is made on lacks rows of the target class or of the other classes, or when
the correction factor c could not be estimated or lies outside 1 to the upper
bound set in the configuration (20 by default). It means that the pipeline or
the dataset is ill-suited to estimating Dark Numbers for that target class.

A warning says when the model learns some of the deliberately wrong labels by
heart: c is above the warning level set in the configuration (10 by default),
or the model fits its training rows clearly better than rows it has not seen.
c corrects for this, but with uncertainty, and a pipeline that learns less by
heart gives a more reliable Dark Number.

### Dark Numbers in detail (JBG 1.3)

**What is estimated.** For a target class T, the Dark Number D estimates the
hidden share: of the rows registered as another class, the share that really
belong to T. Multiplied by the number of rows registered as another class, it
gives the estimated number of hidden cases. It is computed separately for
each target class, the target class against all the others.

**The equation** (linear method, separated alpha, the default):
`D = min(c · α_FP · (1 − TN_r) · (1 + α_FN · (1 − TP_r)), 1)`

- `1 − TN_r = FP / (FP + TN)`: the share of the rows registered as another
  class that the model predicts as T. These are the candidates for hidden
  cases. Without the other factors, `min((1 − TN_r) · (2 − TP_r), 1)` is the
  basic estimate of the hidden share.
- `1 − TP_r = FN / (TP + FN)`: the share of T's own rows that the model
  misses. A model that misses known cases also misses hidden ones, so the
  candidates are scaled up by 1 plus this share. It is a cautious version of
  dividing by TP_r: equal for good models, more restrained for weak ones.
- `α_FP`: the mean probability of T on the false positives. Not every false
  positive is a hidden case, some are plain model errors. A confident false
  positive counts almost fully, an uncertain one little (soft counting).
- `α_FN`: the mean probability of not being T on the false negatives. It
  weighs the misses only, so with no misses the scaling factor is 1.
- `c`: the correction factor for overtraining, from the flip test. A share of
  T's rows is deliberately given another class (20 % by default, spread over
  the other classes by their size) and a copy of the model is trained, in 4
  parts and 2 repeats (by default). The parts are the same on every computer,
  whatever its number of processor cores, so c is the same. Each copy is
  asked about two kinds of
  rows: the relabelled rows it was trained on (it recognises a share `r_in` of
  them as T) and T's rows in the part it has not seen (a share `r_unseen`).
  `c = r_unseen / r_in`, at least 1. A model that learns wrong labels by heart
  recognises far fewer of the rows it was trained on, so `c` is large; a model
  that does not overtrain recognises both kinds about equally, so `c` is about
  1. The model's ordinary misses affect both shares alike and cancel in the
  ratio; they are counted once, by the second factor. The calculation table shows `c` with a 90 % interval and a
  quality, and the two factors it is made of.
- The result is capped at 100 %. A value above it means that the estimate
  has broken down for that target class, and the view says so.

**Two readings.** A switch at the top of the Dark Numbers view shows either
the share among the other classes (as above), or the growth of the target
class: how much it would grow if the hidden cases were added,
`g = D · N_rest / N_target`, where N_rest and N_target are the rows
registered as another class and as the target class in the same estimate.
The growth is shown as a percentage and a factor, with the estimated number
of hidden cases, the registered cases, and the share of all real cases that
were missing from the register, `g / (1 + g)`. Like D, it assumes that the
rows registered as the target class belong to it. With a rare target class,
small changes in D give large changes in the growth.

**The four estimates** are made with the cross-trained model on the test
part, with the cross-trained model on all data, with the final model on all
data, and combined. The test part is new to the model, so `c` is not used
there. The other three include rows the model was trained on and are
corrected with `c`. The four model variants are shown sorted from the lowest
to the highest and together form an interval with subintervals. There is no
expected order between them.

**Dark Numbers per category.** With **Compute a weighted average by
stratifying over** set to a column, such as a fund, the run first computes the
Dark Numbers as usual, with one common model for all rows. Then, for each
category, it trains two temporary models on the category's rows, with the
same pipeline and the hyperparameters the common run chose (no new parameter
search): the cross-trained one on the category's rows of the common training
part, the final one on all its rows. The category's four estimates, its `c`
and its value are then computed as for the common model. The temporary models
are not saved. Each category is weighted by its share of the rows. A category
whose estimate is undefined (too few rows, no rows of the target class, or
only one class) is left out of that estimate's average, and the other
categories' weights are renormalised; the table says how many categories each
average rests on. A category is left out of the weighted average altogether,
with weight 0 % and the reason in its fold, when it has too few known positives
for the correction factor, or when a model's `c` could not be estimated
directly or rests on a rediscovery clearly below 5 % (the level where the log
warns that `c` is unstable). Clearly below means that also the upper limit of a
90 % interval for the mean rediscovery over the flip test's folds is below 5 %,
so a category just under 5 % within the uncertainty is kept; the calculation
table shows the limit as "Rediscovery, upper (90 %)". The minimum number of known positives follows from how
`c` is estimated: in each of the 4 correction folds the model is trained on
three quarters of the category's training part, a share of whose positives
(the flip rate, 20 % by default) is relabelled, and the last quarter is
unseen. Each fold needs at least 20 relabelled and 20 unseen positives, so
that one rediscovered row is at most 5 %, which with 20 % relabelled means at
least 134 known positives in the training part. A category with fewer is left
out before its models are trained, which also saves time. The numbers of a
category left out for its `c` are still shown in its fold. Each fold also has
the category's own calculation table and confusion matrices, laid out as the
common model's, so you can see in detail why it was kept or left out (a
category left out for too few positives has none, as no models were trained). The weighted average's value is found on all rows, in the same way as the
common model's value (the same rows, value column, selection, method and
share counted), with each estimate's weighted Dark Number in place of the
common one. It therefore covers the categories left out too, assuming they
have the average rate. Each category's own value, in its fold, covers its own
rows. Results shows the weighted average first, each category in a folded
section with its rows, its share of the data and its weight in the average
(0 % when left out),
and then the common model's result, so the two can be compared. The
categories are shown as shares among the other classes. Expect the run to take
about as long again per category for the Dark Numbers. A small category gives
uncertain estimates: its test part is small and `c` is estimated from few
rows. A category left out because it has no target-class rows may well have
no hidden cases either, so the average can then be somewhat high. The progress
bar says which category it is on ("category 3 of 24"); the category names are
kept in the run's results and never written to the log.

**Undefined estimates.** An estimate is undefined when the part of the data
it is made on lacks rows of T or of the other classes, or when `c` could not
be estimated or lies outside 1 to the upper bound (20 by default). That means
the pipeline or the dataset is ill-suited to the problem for that target
class. With no false positives the Dark Number is 0 whatever `c` is.

**Warnings.** When `c` is above the warning level (10 by default), the model
learns some of the deliberately wrong labels by heart; `c` corrects for it,
with uncertainty. The calculation table says so for each estimate.

**Settings.** The configuration's Dark Numbers section sets, besides the
flip fraction and the sampling, the repeats in the flip test (2 by default;
each adds 4 model fits and narrows `c`'s interval, useful with a rare target
class), the upper bound for `c` (20) and the warning level (10). The values
used are shown with the equation and stored with the result.

**Logistic regression when c cannot be used.** If `c` is above the upper
bound or cannot be estimated for some target class, the whole computation is
repeated with logistic regression in place of the pipeline's algorithm. The
other steps of the pipeline are kept. It is on by default and switched off with
the box **Use logistic regression when c cannot be used** in the Dark Numbers
section. The Dark Numbers view always says when it happened, for which target
classes and which algorithm was replaced.

**The value of a Dark Number.** With a **Value column** in the Dark Numbers
section, for instance an amount, each Dark Number also gets a value: the
**Sum** or **Average** of the hidden rows in that column. The hidden rows are
among the rows of the other classes, those that are not the target class.
Each estimate's Dark Number applies to all the rows of the other classes, also
the estimate made on the test part, so the values are in proportion to the Dark
Numbers. Each
such row is hidden with probability D, either uniformly or **weighted by the
model's probability** of the target class (then rows the model sees as likely
are more often taken as hidden, with the same number of hidden rows on
average). The result is a mean with bounds at minus and plus one standard
deviation, on the far right of the table of estimates and of the calculation table. The
settings are last in the Dark Numbers section, after the equation. A sum over
all rows is computed exactly. An average, or a sample of **Rows to sample**, is
found by sampling, as many times as **Sampling iterations** says. A sample gives the same value on average, since the sum is scaled up by
the number of rows divided by the sample's size, but a wider spread, so for a
sum **Rows to sample** is best left empty. Missing values
count as 0 in a sum and are left out of an average. The column is a
numeric column of the training dataset. With **Pass on metadata** (under Type
of run) it may also be a column the model does not use, marked as ignored: it
is then read for the value alone and matched to the rows by their ID. Numbers
written the Swedish way, such as 1 234,50, are read correctly.

**Share of the value counted.** If only part of a case's value counts, for
instance the share of an amount found to be paid in error, set it with the
slider **Share of the value counted** (100 % by default: the whole value). The
share of a hidden case can never be seen, so this is an assumption, one figure
for all hidden cases. Take the known cases' amount-weighted share: their total
share amount divided by their total amount, not the average of the cases'
shares. Where large cases have smaller shares, the average would overstate the
value; the amount-weighted share gives the right total for an amount mix like
the known cases', whatever the shares' distribution. Mind the denominator. Say
three payments of 1,000, 4,000 and 2,000 kr, where 900 and 1,600 kr were found
to be paid in error in the first two and nothing in the third. The average of
the two cases' shares is 65 %, their amount-weighted share is 50 % (2,500 /
5,000), and the share of all payments found in error is 35.7 % (2,500 /
7,000). Only the 50 % belongs on the slider. The 35.7 % already includes the
payments without error, and choosing which rows are hidden cases is the Dark
Number's own job, so it would count that twice. A figure on another basis, such
as a share of days rather than of money, does not belong there either. Take the
share from cases old enough to have been fully handled, one figure per set of
rules (such as a benefit regime), and use a configuration per set. The value, its standard
deviation and both bounds are multiplied by it, and "Value found as" then
says, for example, "60 % counted". The ± bounds do not include how much the
share varies between cases: over many hidden cases that variation largely
evens out, and its shape and link to the amount are not known for hidden
cases. Nor do they include whether hidden cases differ from those found, for
instance by amount or type. To see how much the share matters, run with
different figures, for instance the national share and that of an amount
band. A column filled in only for known cases, such as the share paid in
error, must not be a feature: it would tell the model which rows are known
cases and hide the others. Give it the role Ignored.

**Other forms.** Without alpha, D uses `(2 − TP_r)` without weights. The
single-alpha and non-linear forms are kept as they were, with the same cap and
the same use of `c`.

**Sampling in the correction test.** The configuration's Dark Numbers
section chooses how the test behind c samples the data. "As the pipeline"
(the default) uses the winning pipeline's own over- and undersampling. When the target class is the majority class and the pipeline uses
SMOTE, the deliberately relabelled rows become the class SMOTE grows, which
can make c too high; the Dark Numbers view then warns. "None", "SMOTE",
"SMOTE from unflipped rows" (synthetic rows only from rows that were not
relabelled) and "Undersampling (1 : 1)" replace the pipeline's sampling in
the test only. Ordinary training is not affected.

**c's parts.** The calculation table shows, beside c, the two factors it is
made of: "c in the training rows" (`1 / r_in`) and "c in the unseen part"
(`1 / r_unseen`), and c's 90 % interval and quality (reliable, uncertain, not
estimable). An uncertain c is used, but the view says so. The validation study
(in `docs/dark_numbers/`) showed that this c brings the estimates on all data
as close to the truth as the test-part estimate.

**Version and settings.** The equation section names the method version and
the settings used (flip fraction, folds and repeats, the bounds on c, the
memorisation rule, the random seed). Older runs without such a record show
their values as they were saved, with a note.

**What comes next.** Planned are methods that estimate the hidden share
directly, with intervals. The plan is in `docs/dark_numbers/` in
the repository.

In **Mispredictions** of an SQL run you can correct classes that are wrong
in the source data. Choose the **Right class** for the rows, then **Review
the corrections**. A page shows the changes, and only when you choose
**Write the corrections** are they written to the source table with your SQL
sign-in, all at once or none. The sign-in must be allowed to change the
table. Corrected rows are marked, and the corrections are listed below the
table; **Undo** writes the old class back. The next training uses the
corrected classes.

For a CSV run it works the same way, but the corrections are saved in a new
version of the dataset's file, which every later run reads; the uploaded file
is kept. The dataset needs validating again. **Download CSV** on the Dataset
tab downloads the file with the corrected classes.

In **Dark Numbers** each estimate is also shown in percent, with a bar on
the target class's scale, and below the table the range from the smallest
to the largest estimate.

Wide tables have a scrollbar both below and above the table.

## Models

The models the training runs have created, with where they came from and
their key figures, and the model's remaining runs. **Choose model** makes an
available model the one used for prediction. **Delete the model…** deletes
it with its files and the prediction runs made with it.

## Prediction

Prediction uses the model chosen on the Models tab.

- **SQL projects**: predict the training dataset's rows without a class, or
  a registered prediction dataset that is compatible with the training
  dataset. The predictions are written to the prediction table in SQL
  Server. A table without a class column is predicted in full.
- **CSV projects**: predict the training dataset's rows without a class, or
  a prediction (or mixed) dataset with the same columns. The rows without a
  class are predicted; a file without a class column is predicted in full.
  If the file does not fit the model, or every row already has a class, the
  tab says so before anything starts.

When the run has finished, the predictions are shown page by page, and they
can be downloaded as a file with **Download the predictions**. In CSV
projects, **Download with the original columns** downloads the predictions
together with all columns of the predicted rows, from the file the prediction
read.

## Run History

The tab lists every run in the project: training runs, prediction runs and
feature investigations, the latest 1000. If there are more, the tab says so. The list can be filtered on kind, status, dataset and
configuration.

A selected run shows what ran, its duration and its results: the winning
pipeline, the evaluation on test data and, if Dark Numbers were computed, the
interval for each target class. Below are the settings where the run differs
from the configuration's current version, and the column roles where it
differs from the dataset's current roles. The settings come from the
configuration version the run used, the column roles from the run itself.

**Run again** starts a training run or feature investigation again with the
same configuration version and dataset. The dataset's current data and column
roles are used, and the Training tab shows the progress. It is not possible
while another run is going on in the project. Prediction runs are not run
again here.

Tick two runs and choose **Compare** to see them side by side: the results
first, then every setting and column role where they differ.

## Settings

The tab at the far right holds the settings of this browser:

- **Language**: Swedish or English.
- **Export format**: Excel or CSV, for the **Export** button of each view.

Choose **Save**.

Under **Server**, the server's own settings are shown, read-only: how users
sign in to JBG, the SQL Server and its driver, and for each of the three kinds
of data JBG keeps its catalog and schema: the source data datasets are read
from, the predictions it writes (with the default table) and the metadata
store, where projects, datasets, configurations, runs and models are kept.
Then the data folder, how many runs go at the same time, CPUs and memory. All
three kinds of data use the one SQL Server. Settings with names from earlier
versions are listed with the name to use instead; they are still read in this
version. They are set on
the server in `.env` (in Azure, in the App Service application settings) and
read when the server starts. Passwords and user names are never shown. If
the metadata store is in the same database as the data, a warning is shown:
a data load that replaces that database's tables would also remove the
projects and everything in them.

## Good to know

- Logs and predictions may contain values from your data and are shown only
  to the person who started the run.
- Every run keeps its results in a folder of its own on the server.
- **Deleting**: what owns something takes it with it. A run takes its log
  and result files; a model its files and its prediction runs; a
  configuration its versions, its training runs and their models; a
  dataset its file versions, the runs on it and the models trained on it; a
  project everything in it. CSV file versions that nothing uses any more are
  cleaned up when a dataset is deleted. A page
  first lists exactly what is deleted and what stays; **Delete** (orange)
  carries it out and cannot be undone. Nothing is deleted while a run that
  would go is queued or running. When a training run is deleted but its
  model is kept, only the run's settings are kept for the model, hidden.
  Tables in SQL Server are never changed: predictions and corrections
  already written stay.
- This tab shows the program's version.
- **Moving to SQL Server**: projects, datasets, configurations, runs and
  models are kept in the local file `output/run_jobs/jobs.sqlite` or in a
  database of their own on SQL Server (see **Settings** → **Server**). To move
  them when SQL Server becomes available, stop the server, name the database
  in `JBG_SQL_HOST`, `JBG_METADATA_CATALOG` and `JBG_METADATA_SCHEMA`
  in `.env` and run `python scripts/migrate_metadata_store.py --to-sql` in the
  repository's root folder. The script first shows the number of rows in both
  stores without changing anything. Add `--copy` to copy. Everyone's data is
  copied with the same IDs in a single transaction, and the source is never
  changed. Model files, CSV files and results stay where they are. The script
  refuses while a run is running or when the same IDs already exist in the
  target. The other way, use `--to-sqlite`.
