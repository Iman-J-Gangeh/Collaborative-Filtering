CSC 466 Lab 6 README

Team members:
- Iman Jabbarzadeh Gangeh
- Chloe Olivas

Files:
- cf.py: collaborative filtering methods, evaluation 
- EvaluateCFRandom.py: random sampling evaluator
- EvaluateCFList.py: user list evaluator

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

