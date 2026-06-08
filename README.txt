CSC 466 Lab 6 README

Team members:
- Iman Jabbarzadeh Gangeh
- Chloe Olivas

Files:
- cf.py: shared parser, collaborative filtering methods, and evaluation code
- EvaluateCFRandom.py: random sampling evaluator
- EvaluateCFList.py: user-specified list evaluator

How to run:

python EvaluateCFRandom.py Method Size Repeats
python EvaluateCFList.py Method Filename

Examples:

python EvaluateCFRandom.py 1 20 3
python EvaluateCFRandom.py 5 50 2
python EvaluateCFList.py 4 SimpleTest.csv

Implemented methods:

1) mean utility user based 

2)  weighted sum cosine

3) weighted sum pearson

4) adjusted weighted sum pearson

5) weighted KNN cosine

Output:
For each valid test case, the programs print:
userID,itemID,Actual_Rating,Predicted_Rating,Delta_Rating

The programs also print MAE, a confusion matrix, precision, recall, F1, and overall accuracy.
The recommendation rule is predicted rating >= 5, and the ground truth rule is actual rating >= 5.
