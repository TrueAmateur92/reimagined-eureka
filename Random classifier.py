import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from IPython.display import Image
from sklearn.tree import export_graphviz
import pydotplus

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

X_train, X_test, y_train, y_test = train_test_split(df, iris.target, test_size=0.3)

params = {
    'criterion':['gini', 'entropy'],
}
rfc = RandomForestClassifier(n_estimators=10, max_samples=0.7)
clf = GridSearchCV(rfc, params, cv=5).fit(X_train, y_train)
print(clf.best_estimator_)

model = clf.best_estimator_

for i, estimator in enumerate(model.estimators_):
    dot_data = export_graphviz(estimator)
    graph = pydotplus.graph_from_dot_data(dot_data)
    graph.write_png('tree' +str(i)+ '.png')
    display(Image(graph.create_png()))