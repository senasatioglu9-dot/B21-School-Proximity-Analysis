import tempfile
from qgis.core import *
import numpy as np
from sklearn.ensemble import IsolationForest

layer = QgsProject.instance().mapLayersByName(
    "School_Transport_Distance.csv — schools_transport_distance_mamak"
)[0]

exec("""
from qgis.PyQt.QtCore import QVariant
from pathlib import Path
features = list(layer.getFeatures())
X = np.array([[float(f['distance']), float(f['distance_2'])] for f in features])
model = IsolationForest(n_estimators=100, contamination=0.10, random_state=42)
labels = model.fit_predict(X)
scores = model.decision_function(X)
result = QgsVectorLayer("Point?crs=EPSG:32636", "Schools_Isolation_Forest", "memory")
provider = result.dataProvider()
provider.addAttributes(list(layer.fields()) + [
    QgsField("IF_Class", QVariant.String),
    QgsField("IF_Score", QVariant.Double)
])
result.updateFields()
for f, label, score in zip(features, labels, scores):
    new_f = QgsFeature(result.fields())
    new_f.setGeometry(f.geometry())
    new_f.setAttributes(f.attributes() + [
        "Outlier" if label == -1 else "Normal",
        float(score)
    ])
    provider.addFeatures([new_f])
result.updateExtents()
path = str(Path(tempfile.mkdtemp()) / "Schools_Isolation_Forest.gpkg")
options = QgsVectorFileWriter.SaveVectorOptions()
options.driverName = "GPKG"
assert not Path(path).exists(), "Output file already exists"
status = QgsVectorFileWriter.writeAsVectorFormatV3(result, path, QgsProject.instance().transformContext(), options)
assert status[0] == QgsVectorFileWriter.NoError, status
saved = QgsVectorLayer(path, "Schools_Isolation_Forest", "ogr")
assert saved.isValid()
pass
print("Total:", saved.featureCount())
print("Normal:", sum(labels == 1))
print("Outliers:", sum(labels == -1))
print("Saved:", path)
""")


# Sensitivity analysis
for c in [0.05, 0.10, 0.15]:
    test_model = IsolationForest(
        n_estimators=100,
        contamination=c,
        random_state=42
    )
    test_labels = test_model.fit_predict(X)
    print("Contamination:", c,
          "| Normal:", sum(test_labels == 1),
          "| Outliers:", sum(test_labels == -1),
          "| Agreement:",
          round(np.mean(test_labels == labels)*100, 2))