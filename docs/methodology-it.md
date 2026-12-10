# Spiegazione dettagliata del progetto

## 1. Caricamento e analisi iniziale

- **Dataset:** UCI Parkinson’s Data Set, contiene parametri vocali di soggetti sani e affetti da Parkinson.
- **EDA:** Stampo shape, colonne, prime righe e distribuzione delle classi per capire se il dataset è bilanciato (non lo è: più malati che sani).
- **Visualizzazione:** Salvo un grafico della distribuzione delle classi.

## 2. Train/Test split

- Uso `train_test_split` con stratificazione: così la proporzione tra sani e malati resta uguale sia nel training che nel test set.
- **Motivo:** Evito che il modello impari solo la classe più frequente.

## 3. Scaling delle feature

- **StandardScaler:** porto tutte le feature a media 0 e deviazione standard 1.
- **Perché serve?**  
  Modelli come KNN, SVM e Logistic Regression sono sensibili alla scala delle variabili: se una feature ha valori molto grandi, può dominare la distanza o il peso.
- **Perché StandardScaler e non MinMaxScaler?**  
  StandardScaler è più robusto agli outlier e più adatto per modelli lineari e basati su distanze.
  MinMaxScaler porta i dati tra 0 e 1, ma può essere influenzato dagli outlier.
- **Perché non ho scalato Random Forest?**  
  Gli alberi non sono influenzati dalla scala delle feature.

## 4. Logistic Regression

- **Cos’è:** Modello lineare di classificazione, usato come baseline.
- **Come funziona:** Trova un iperpiano che separa le classi massimizzando la probabilità logistica.
- **Tuning:** Uso GridSearchCV per trovare il miglior parametro di regolarizzazione C.
- **Perché:** È semplice, interpretabile e serve come riferimento per confrontare modelli più complessi.

## 5. K-Nearest Neighbors (KNN)

- **Cos’è:** Modello basato sulle distanze: per classificare un punto, guarda le classi dei suoi K vicini più prossimi.
- **Da dove viene la K?**  
  K è il numero di vicini considerati.
- **Come l’ho scelto:** Uso GridSearchCV per testare diversi valori di K (3, 5, 7, 9, 11) e scelgo quello che dà la miglior accuratezza in cross-validation.
- **Altri parametri:**  
  - `weights`: se tutti i vicini contano uguale (uniform) o se quelli più vicini pesano di più (distance).
  - `p`: tipo di distanza (1=Manhattan, 2=Euclidea).
- **Perché serve lo scaling?**  
  Perché la distanza tra i punti dipende dalla scala delle feature.

## 6. Support Vector Machine (SVM, kernel RBF)

- **Cos’è:** Modello che cerca il margine massimo tra le classi, può usare kernel per separazioni non lineari.
- **Kernel RBF:** Permette di separare dati non linearmente separabili.
- **Tuning:**  
  - `C`: regolarizzazione (quanto penalizzare gli errori).
  - `gamma`: quanto è “larga” la zona di influenza di ogni punto.
  - Scelti con GridSearchCV.
- **Perché serve lo scaling?**  
  SVM calcola distanze nello spazio delle feature, quindi la scala è fondamentale.

## 7. Random Forest

- **Cos’è:** Insieme di alberi decisionali addestrati su sottoinsiemi diversi dei dati e delle feature.
- **Perché non serve scaling?**  
  Gli alberi dividono i dati in base a soglie, non a distanze.
- **Tuning:**  
  - `n_estimators`: numero di alberi.
  - `max_depth`: profondità massima degli alberi.
  - `min_samples_split`: minimo campioni per split.
  - Scelti con GridSearchCV.
- **Feature importance:**  
  Random Forest calcola quanto ogni feature contribuisce alle decisioni (importanza).
  Salvo sia la tabella CSV che il grafico delle 10 feature più importanti.

## 8. Valutazione e confronto

- **Metriche:**  
  - Accuracy: percentuale di previsioni corrette.
  - Precision: quanti dei positivi previsti sono davvero positivi.
  - Recall: quanti dei veri positivi sono stati trovati.
  - F1-score: media armonica di precision e recall.
- **Confusion matrix:**  
  Mostra previsioni corrette e sbagliate per ogni classe.
- **Confronto:**  
  Salvo una tabella con tutte le metriche per ogni modello.

## 9. PCA (Principal Component Analysis)

- **Cos’è:** Tecnica di riduzione della dimensionalità che proietta i dati su nuove variabili (componenti principali) che spiegano la maggior parte della varianza.
- **Perché la uso?**  
  Solo per visualizzare i dati in 2D e vedere se le classi sono separabili graficamente.
  Non viene usata per addestrare i modelli.
- **Cosa rappresentano PC1 e PC2?**  
  Sono combinazioni lineari delle feature originali che spiegano la maggior parte della varianza nei dati.

## 10. Output

- **Grafici** (distribuzione classi, confusion matrix, feature importance, PCA) → `figures`
- **Tabelle/dati** (feature importance CSV, confronto metriche) → `reports`

## 11. Conclusioni

- Stampo quale modello ha ottenuto le migliori prestazioni (in genere Random Forest).
- Tutti i risultati sono salvati nelle cartelle dedicate.

