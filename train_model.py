import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings("ignore")

def train_and_save_model():
    print("=" * 60)
    print("ENTRENAMIENTO DE MODELO LOGISTIC REGRESSION - FINTECH")
    print("=" * 60)
    
    # Cargar datos desde seaborn
    print("\n[1/6] Cargando datos desde archivo CSV...")
    try:
        df = pd.read_csv(r"C:\Users\andre\OneDrive\Documentos\Proyecto Final MSE\base_anon_educativa - base_anon_educativa.csv")
        print(f"Dataset cargado: {df.shape[0]} registros, {df.shape[1]} columnas")
    except Exception as e:
        print(f"Error al cargar el archivo: {e}")
        return
    
    # Crear variable objetivo churn_next_month en df
    df['churn_next_month'] = np.where(
        (df['dias_activos_mes'] == 0) |
        (df['crecimiento_tpv_mom_pct'] <= -70) |
        (df['recencia_dias'] > 30),
        1, 0
    )

    print(df['churn_next_month'].value_counts())

    target_column = 'churn_next_month'

    # Preprocesamiento: codificar variables categoricas
    print("\n[2/6] Preprocesando datos...")
    df_prep = df.copy()
    
    # Convertir sex a numerico: female=0, male=1
    df_prep['genero'] = df_prep['genero'].map({'female': 0, 'male': 1})
    
    # Separar features (X) y target (y)
    X = df_prep.drop(target_column, axis=1)
    y = df_prep[target_column]

    # One-hot encoding automático para todas las variables categóricas
    X = pd.get_dummies(X, drop_first=True)

    print(f"Total features después de encoding: {X.shape[1]}")
    print(f"Valores nulos antes de imputación: {X.isnull().sum().sum()}")
    
    # Division train/test estratificada (80-20)
    print("\n[3/6] Dividiendo datos en train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]} registros")
    print(f"Test: {X_test.shape[0]} registros")
    
    # Configurar pipeline: imputacion + modelo

    print("\n[4/6] Seleccionando Top 10 features por correlación...")

    # Unir X_train y y_train para calcular correlaciones
    df_corr = pd.concat([X_train, y_train], axis=1)
    corr_matrix = df_corr.corr()

    # Seleccionar 10 variables con mayor correlación absoluta con target
    top10_features = (
        corr_matrix['churn_next_month']
        .abs()
        .sort_values(ascending=False)
        .index[1:11]
        .tolist()
    )

    print("Top 10 features seleccionadas:", top10_features)

    # Subset con esas columnas
    X_train_top10 = X_train[top10_features]
    X_test_top10 = X_test[top10_features]

    
    print("\n[5/6] Entrenando modelo ENSAMBLE (Voting Classifier)...")

    # Modelos base
    logreg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    knn = KNeighborsClassifier(n_neighbors=5)
    dt = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)

    # Ensamble con soft voting
    ensemble = VotingClassifier(
        estimators=[
            ('logistic', logreg),
            ('knn', knn),
            ('tree', dt)
        ],
        voting='soft',
        n_jobs=-1
    )

    # Pipeline con imputación + ensamble
    pipeline_ensemble = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', ensemble)
    ])

    # Entrenar
    pipeline_ensemble.fit(X_train_top10, y_train)

    # ==========================================================
    # EVALUACIÓN
    # ==========================================================

    print("\n[5/6] Evaluando en conjunto de test...")

    y_pred = pipeline_ensemble.predict(X_test_top10)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, pipeline_ensemble.predict_proba(X_test_top10)[:,1])

    print(f"\nResultados en Test (Voting Ensemble):")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")

    # ==========================================================
    # GUARDAR MODELO
    # ==========================================================

    print("\n[6/6] Guardando modelo y metadata...")

    joblib.dump(pipeline_ensemble, 'model_ensemble_top10.pkl')
    joblib.dump(top10_features, 'feature_columns.pkl')

    print("\nArchivos generados:")
    print("  - model_ensemble_top10.pkl")
    print("  - feature_columns.pkl")
    
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 60)

if __name__ == "__main__":
    train_and_save_model()