import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def main():
    # 1. ЗАГРУЗКА ДАННЫХ
    # Укажи здесь точное название своего файла, если оно не data.csv
    file_name = "data.csv" 
    
    if not os.path.exists(file_name):
        print(f"❌ Ошибка: Файл {file_name} не найден в корне!")
        return

    print(f"📂 Читаем датасет {file_name}...")
    df = pd.read_csv(file_name)

    # 2. ПОДГОТОВКА ПРИЗНАКОВ И ТАРГЕТА
    # payload — это текст запроса, injection_type — это тип атаки (LEGAL, XSS, SHELL и т.д.)
    X = df['payload'].astype(str)
    y = df['injection_type']

    # Разделяем на обучение и тест (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. ВЕКТОРИЗАЦИЯ (Перевод текста в числа)
    # Используем TF-IDF, чтобы модель понимала важность символов и слов
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), analyzer='char') 
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. ОБУЧЕНИЕ МОДЕЛИ
    print("🧠 Обучаем RandomForest...")
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # 5. ОЦЕНКА РЕЗУЛЬТАТОВ
    y_pred = model.predict(X_test_tfidf)
    report = classification_report(y_test, y_pred)
    
    print("\n✅ Результаты обучения:")
    print(report)

    # 6. СОХРАНЕНИЕ ОТЧЕТА И ГРАФИКА
    with open("1 классификация/reports/report.txt", "w") as f:
        f.write(report)

    # Рисуем матрицу ошибок (преподы это любят)
    plt.figure(figsize=(10, 7))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=model.classes_, yticklabels=model.classes_)
    plt.xlabel('Предсказано')
    plt.ylabel('Реально')
    plt.title('Матрица ошибок классификации атак')
    plt.savefig("1 классификация/reports/confusion_matrix.png")

    # 7. СОХРАНЕНИЕ МОДЕЛИ
    # Сохраняем и саму модель, и векторизатор (без него модель не поймет новые данные)
    joblib.dump(model, "1 классификация/model.pkl")
    joblib.dump(vectorizer, "1 классификация/vectorizer.pkl")
    
    print("\n💾 Все сохранено: модель в .pkl, отчеты в папке reports/")

if __name__ == "__main__":
    main()
