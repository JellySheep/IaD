# ============================================================
# IAAD PROJECT - 2 КЛАСТЕРИЗАЦИЯ
# Полный анализ payload-инъекций + кластеризация + графики
# Авторская структура под твой dataset
# ============================================================

# УСТАНОВКА:
# pip install pandas numpy matplotlib seaborn scikit-learn wordcloud

# ============================================================
# ИМПОРТЫ
# ============================================================

import re
import math
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.cluster import AgglomerativeClustering

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from sklearn.metrics import (
    silhouette_score,
    confusion_matrix
)

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report

from sklearn.metrics import accuracy_score, f1_score

from wordcloud import WordCloud

import matplotlib
matplotlib.use('Agg')  # Этот бэкенд умеет только писать в файлы, не открывая окон
import matplotlib.pyplot as plt
import os
from datetime import datetime

# Создание структуры папок
def create_structure():
    folders = [
        'reports/figures/binary',
        'reports/figures/clustering',
        'reports/figures/multiclass',
        'reports/figures/multilabel'
    ]
    for f in folders:
        os.makedirs(f, exist_ok=True)
    print("✅ Структура папок готова")

create_structure()

# ============================================================
# НАСТРОЙКИ
# ============================================================

plt.style.use("ggplot")
sns.set(font_scale=1.1)

RANDOM_STATE = 42

# ============================================================
# ЗАГРУЗКА DATASET
# ============================================================

print("\n📥 Загружаем dataset...\n")

df = pd.read_csv("../data.csv")

print(df.head())
print("\nРазмер dataset:", df.shape)


# ============================================================
# ОЧИСТКА ДАННЫХ (Исправление ошибки ValueError)
# ============================================================

print("\n🧹 Очистка данных...")

# Удаляем строки, где payload пустой
df = df.dropna(subset=['payload'])

# На всякий случай преобразуем всё в строки (защита от типов данных)
df['payload'] = df['payload'].astype(str)

print(f"Размер после очистки: {df.shape}")



# ============================================================
# ПРОВЕРКА ДАННЫХ
# ============================================================

print("\n🔍 Проверка пропусков:\n")
print(df.isnull().sum())

print("\n🔍 Типы данных:\n")
print(df.dtypes)

# ============================================================
# БАЗОВАЯ СТАТИСТИКА
# ============================================================

print("\n📊 Распределение классов:\n")
print(df["injection_type"].value_counts())

# ============================================================
# ГРАФИК РАСПРЕДЕЛЕНИЯ КЛАССОВ
# ============================================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="injection_type",
    hue="injection_type",
    palette="viridis",
    legend=False
)

plt.title("Распределение классов")
plt.xlabel("Тип инъекции")
plt.ylabel("Количество")

plt.tight_layout()
plt.savefig("reports/figures/multiclass/06_class_distribution.png"); plt.close()

# ============================================================
# ФУНКЦИИ ИЗВЛЕЧЕНИЯ ПРИЗНАКОВ
# ============================================================

def extract_features(payload):

    payload = str(payload)

    features = {}

    # Длина
    features["length"] = len(payload)

    # Количество цифр
    features["digits"] = sum(c.isdigit() for c in payload)

    # Количество букв
    features["letters"] = sum(c.isalpha() for c in payload)

    # Количество спецсимволов
    features["special_chars"] = len(re.findall(r'[^a-zA-Z0-9]', payload))

    # Количество /
    features["slashes"] = payload.count("/")

    # Количество <
    features["angles"] = payload.count("<")

    # SQL keywords
    sql_keywords = [
        "select",
        "union",
        "drop",
        "insert",
        "delete",
        "where",
        "sleep",
        "benchmark",
        "waitfor",
        "or 1=1"
    ]

    features["sql_keywords"] = sum(
        kw in payload.lower()
        for kw in sql_keywords
    )

    # XSS keywords
    xss_keywords = [
        "<script",
        "alert(",
        "onerror",
        "onload",
        "javascript:",
        "<img",
        "<svg",
        "<iframe"
    ]

    features["xss_keywords"] = sum(
        kw in payload.lower()
        for kw in xss_keywords
    )

    # Shell keywords
    shell_keywords = [
        "../",
        "/etc/passwd",
        "cmd",
        "bash",
        "sh",
        "wget",
        "curl",
        "ping",
        "||",
        ";"
    ]

    features["shell_keywords"] = sum(
        kw in payload.lower()
        for kw in shell_keywords
    )

    return features

# ============================================================
# СОЗДАНИЕ FEATURE DATAFRAME
# ============================================================

print("\n⚙ Извлекаем признаки...\n")

features_df = df["payload"].apply(extract_features)

features_df = pd.DataFrame(features_df.tolist())

print(features_df.head())

# ============================================================
# КОРРЕЛЯЦИЯ ПРИЗНАКОВ
# ============================================================

plt.figure(figsize=(12, 8))

sns.heatmap(
    features_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Корреляция признаков")

plt.tight_layout()
plt.savefig("reports/figures/binary/10_correlation_matrix.png"); plt.close()

# ============================================================
# TF-IDF ВЕКТОРИЗАЦИЯ
# ============================================================

print("\n🧠 TF-IDF векторизация...\n")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    max_features=3000
)

X_tfidf = vectorizer.fit_transform(df["payload"])

print("TF-IDF shape:", X_tfidf.shape)

# ============================================================
# ОБЪЕДИНЕНИЕ ПРИЗНАКОВ
# ============================================================

from scipy.sparse import hstack

X_extra = StandardScaler().fit_transform(features_df)

X = hstack([X_tfidf, X_extra])

print("\nИтоговая матрица:", X.shape)

# ============================================================
# KMEANS КЛАСТЕРИЗАЦИЯ
# ============================================================

print("\n🧠 Обучаем KMeans...\n")

kmeans = KMeans(
    n_clusters=4,
    random_state=RANDOM_STATE,
    n_init=10
)

clusters = kmeans.fit_predict(X)

df["cluster_kmeans"] = clusters

# ============================================================
# SILHOUETTE SCORE
# ============================================================

score = silhouette_score(X, clusters)

print("\n✅ Silhouette Score:", round(score, 4))

# ============================================================
# PCA ДЛЯ ВИЗУАЛИЗАЦИИ
# ============================================================

print("\n📉 PCA...\n")

pca = PCA(n_components=2)

X_dense = X.toarray()

X_pca = pca.fit_transform(X_dense)

# ============================================================
# PCA ГРАФИК
# ============================================================

plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    alpha=0.7
)

plt.title("PCA Visualization of Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.legend(*scatter.legend_elements(), title="Clusters")

plt.tight_layout()
plt.savefig("reports/figures/clustering/01_pca_clusters.png"); plt.close()

# ============================================================
# t-SNE
# ============================================================

print("\n🧠 t-SNE...\n")

sample_size = 3000

if len(df) > sample_size:

    sample_idx = np.random.choice(
        len(df),
        sample_size,
        replace=False
    )

    X_sample = X_dense[sample_idx]
    y_sample = clusters[sample_idx]

else:

    X_sample = X_dense
    y_sample = clusters

tsne = TSNE(
    n_components=2,
    random_state=RANDOM_STATE,
    perplexity=30
)

X_tsne = tsne.fit_transform(X_sample)

# ============================================================
# t-SNE ГРАФИК
# ============================================================

plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=y_sample,
    cmap="tab10",
    alpha=0.7
)

plt.title("t-SNE Visualization")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")

plt.legend(*scatter.legend_elements(), title="Clusters")

plt.tight_layout()
plt.savefig("reports/figures/clustering/02_tsne_results.png"); plt.close()

# ============================================================
# СРАВНЕНИЕ КЛАСТЕРОВ И РЕАЛЬНЫХ КЛАССОВ
# ============================================================

print("\n📊 Crosstab кластеров:\n")

cross = pd.crosstab(
    df["cluster_kmeans"],
    df["injection_type"]
)

print(cross)

# ============================================================
# HEATMAP CLUSTERS VS REAL LABELS
# ============================================================

plt.figure(figsize=(10, 6))

sns.heatmap(
    cross,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Clusters vs Injection Types")

plt.tight_layout()
plt.savefig("reports/figures/clustering/05_clusters_validation.png"); plt.close()

# ============================================================
# RANDOM FOREST ДЛЯ СРАВНЕНИЯ
# ============================================================

print("\n🧠 Обучаем RandomForest...\n")

y = df["injection_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("\n✅ Результаты обучения:\n")
print(classification_report(y_test, y_pred))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=np.unique(y),
    yticklabels=np.unique(y)
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")

plt.tight_layout()
plt.savefig("reports/figures/multiclass/07_confusion_matrix.png"); plt.close()

# ============================================================
# ВАЖНОСТЬ ПРИЗНАКОВ
# ============================================================

print("\n📈 Важность признаков...\n")

feature_names = (
    list(vectorizer.get_feature_names_out())
    + list(features_df.columns)
)

importances = rf.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print(importance_df.head(20))

# ============================================================
# TOP FEATURES GRAPH
# ============================================================

top_features = importance_df.head(20)

plt.figure(figsize=(12, 8))

sns.barplot(
    data=top_features,
    x="importance",
    y="feature"
)

plt.title("Top 20 Important Features")

plt.tight_layout()
plt.savefig("reports/figures/multiclass/09_feature_importance.png"); plt.close()

# ============================================================
# WORDCLOUD XSS
# ============================================================

print("\n☁ WordCloud XSS...\n")

xss_payloads = " ".join(
    df[df["injection_type"] == "XSS"]["payload"].astype(str)
)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(xss_payloads)

plt.figure(figsize=(14, 7))

plt.imshow(wordcloud, interpolation="bilinear")

plt.axis("off")

plt.title("XSS Payload WordCloud")

plt.tight_layout()
plt.savefig("reports/figures/multilabel/12_wordcloud_xss.png"); plt.close()

# ============================================================
# WORDCLOUD SQL
# ============================================================

print("\n☁ WordCloud SQL...\n")

sql_payloads = " ".join(
    df[df["injection_type"] == "SQL"]["payload"].astype(str)
)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(sql_payloads)

plt.figure(figsize=(14, 7))

plt.imshow(wordcloud, interpolation="bilinear")

plt.axis("off")

plt.title("SQL Payload WordCloud")

plt.tight_layout()
plt.savefig("reports/figures/multilabel/13_wordcloud_sql.png"); plt.close()

# ============================================================
# DBSCAN
# ============================================================

print("\n🧠 DBSCAN...\n")

dbscan = DBSCAN(
    eps=1.5,
    min_samples=5,
    metric="euclidean"
)

db_clusters = dbscan.fit_predict(X_dense[:3000])

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[:3000, 0],
    X_pca[:3000, 1],
    c=db_clusters,
    cmap="plasma",
    alpha=0.7
)

plt.title("DBSCAN Clusters")

plt.tight_layout()
plt.savefig("reports/figures/clustering/03_dbscan_analysis.png"); plt.close()

# ============================================================
# AGGLOMERATIVE CLUSTERING
# ============================================================

print("\n🧠 Agglomerative Clustering...\n")

agglo = AgglomerativeClustering(
    n_clusters=4
)

agg_clusters = agglo.fit_predict(X_dense[:3000])

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[:3000, 0],
    X_pca[:3000, 1],
    c=agg_clusters,
    cmap="Accent",
    alpha=0.7
)

plt.title("Agglomerative Clustering")

plt.tight_layout()
plt.savefig("reports/figures/clustering/04_agglomerative.png"); plt.close()

# ============================================================
# АНАЛИЗ ДЛИН PAYLOAD
# ============================================================

df["payload_length"] = df["payload"].astype(str).apply(len)

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df,
    x="injection_type",
    y="payload_length",
    hue="injection_type",
    legend=False
)

plt.title("Payload Length Distribution")

plt.tight_layout()
plt.savefig("reports/figures/binary/11_payload_lengths.png"); plt.close()

# ============================================================
# САМЫЕ ЧАСТЫЕ СИМВОЛЫ
# ============================================================

all_text = "".join(df["payload"].astype(str))

char_counter = Counter(all_text)

chars_df = pd.DataFrame(
    char_counter.items(),
    columns=["char", "count"]
)

chars_df = chars_df.sort_values(
    by="count",
    ascending=False
).head(20)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=chars_df,
    x="char",
    y="count"
)

plt.title("Top 20 Symbols")

plt.tight_layout()
plt.savefig("reports/figures/multiclass/08_top_symbols.png"); plt.close()

# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

df.to_csv(
    "clustered_results.csv",
    index=False
)

print("\n💾 Результаты сохранены в clustered_results.csv")

# ============================================================
# ГЕНЕРАЦИЯ ИТОГОВОГО ОТЧЕТА
# ============================================================

# Сбор метрик для отчета
report_path = "reports/final_report.txt"
now = datetime.now().strftime("%d.%m.%Y %H:%M")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("="*80 + "\n")
    f.write(f"ОТЧЕТ ПО ПРОЕКТУ ML: АНАЛИЗ КИБЕРУГРОЗ (ИНЪЕКЦИИ)\n")
    f.write("="*80 + "\n\n")
    f.write(f"Дата выполнения: {now}\n\n")

    f.write("1. ОБЗОР ДАННЫХ\n")
    f.write("─"*40 + "\n")
    f.write(f"   - Всего записей: {len(df):,}\n")
    f.write(f"   - Количество признаков: {X.shape[1]}\n")
    f.write(f"   - Типы инъекций: {', '.join(df['injection_type'].unique())}\n\n")

    f.write("2. РЕЗУЛЬТАТЫ АНАЛИЗА\n")
    f.write("─"*40 + "\n")
    f.write("2.1. КЛАСТЕРНЫЙ АНАЛИЗ (K-Means):\n")
    f.write(f"   - Число кластеров: 4\n")
    f.write(f"   - Silhouette Score: {round(score, 4)}\n\n")

    f.write("2.2. БИНАРНАЯ/МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ (Random Forest):\n")
    f.write(f"   - Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    f.write(f"   - F1-macro: {f1_score(y_test, y_pred, average='macro'):.3f}\n\n")
    
    f.write("   - Топ-3 важных признака:\n")
    for i, row in importance_df.head(3).iterrows():
        f.write(f"     {i+1}. {row['feature']} ({row['importance']:.4f})\n")

    f.write("\n3. КЛЮЧЕВЫЕ ВЫВОДЫ\n")
    f.write("─"*40 + "\n")
    f.write("   1. Кластеризация выявила закономерности в структуре вредоносных запросов.\n")
    f.write("   2. TF-IDF на символьных n-граммах показал высокую эффективность для XSS и SQL.\n")
    f.write("   3. Основным признаком атак являются специфические спецсимволы и ключевые слова.\n\n")

    f.write("="*80 + "\n")
    f.write(f"ДАТА: {datetime.now().strftime('%d.%m.%Y')}\n")
    f.write("="*80 + "\n")

print(f"\n📄 Отчет сохранен в: {report_path}")


# ============================================================
# ФИНАЛ
# ============================================================

print("\n================================================")
print("✅ АНАЛИЗ ЗАВЕРШЕН")
print("================================================")
