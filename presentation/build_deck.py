"""Genera presentation/deck.html; poi print_pdf.sh lo stampa in PDF 16:9.

Unico punto da aggiornare prima della consegna: NOTEBOOK_URL (link Google Colab o Drive del
notebook). Finché è vuoto, al suo posto compare un segnaposto giallo.
"""
from pathlib import Path

NOTEBOOK_URL = "https://github.com/giulia-demarco/airline-passenger-satisfaction/blob/main/notebooks/Progetto_Finale_DS.ipynb"
DATASET_URL = "https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction"
AUTRICE = "Giulia De Marco"

HERE = Path(__file__).resolve().parent


def nblink(testo="Notebook e libreria EDA (GitHub)"):
    if NOTEBOOK_URL:
        return f'<a href="{NOTEBOOK_URL}">{testo}</a>'
    return '<span style="background:#ffe08a;color:#12241d;padding:1px 6px">[LINK NOTEBOOK DA INSERIRE]</span>'


slides = []


def slide(body, cls="", n=True):
    slides.append((body, cls, n))


def head(eyebrow, title, dek=""):
    d = f'<p class="dek">{dek}</p>' if dek else ""
    return f'<div class="eyebrow">{eyebrow}</div><h2>{title}</h2>{d}'


def img(name, style=""):
    return f'<img src="img/{name}.png" style="{style}">'


# 1 — copertina
slide(f"""
<div>
  <div class="kicker">Progetto Finale · Data Science · Master start2impact</div>
  <h1>Cosa rende soddisfatto<br>un passeggero</h1>
  <p class="sub">Analisi di 129.880 questionari di una compagnia aerea e modello di machine learning che prevede
  la soddisfazione con un'accuratezza del 96,4% su passeggeri mai visti. Dal modello, le leve su cui investire.</p>
  <div class="rule"></div>
</div>
<div class="meta">
  <div><b>{AUTRICE}</b>Data Scientist</div>
  <div><b>Notebook</b>{nblink()}</div>
  <div><b>Dataset</b><a href="{DATASET_URL}">Dataset pubblico su Kaggle</a></div>
</div>
""", "cover", n=False)

# 2 — brief e approccio
STEPS = [
    ("1", "Split", "80/20 stratificato, prima di guardare i dati", "103.904 train · 25.976 test"),
    ("2", "EDA", "Qualità, mancanti, bilanciamento, categoriche, outlier", "solo sul train"),
    ("3", "Feature", "Correlazione, VIF, Chi², Mutual Information, T-test", "3 feature comuni ai tre test"),
    ("4", "Metrica", "Accuracy, più precision, recall, F1, ROC-AUC sul modello finale", "baseline 56,6%"),
    ("5", "Modelli", "6 modelli, spot check e grid search in 5-fold CV", "strada 1 e strada 2"),
    ("6", "Test", "Valutazione sul test set, mai usato prima", "Random Forest 96,4%"),
]
steps = "".join(f'<div class="step"><div class="n">{n}</div><h3>{t}</h3><p>{d}</p><div class="ex">{e}</div></div>'
                for n, t, d, e in STEPS)
slide(head("Il brief", "Una classificazione binaria: soddisfatto o no?",
           "La compagnia vuole ottimizzare i servizi in volo e a terra. Ogni riga è un passeggero: profilo, viaggio, "
           "14 voti ai servizi (0–5), ritardi. Il target è <i>satisfied</i> contro <i>neutral or dissatisfied</i>.") + f"""
<div class="body"><div class="steps">{steps}</div>
<div class="g2" style="margin-top:22px">
<div class="card tint"><div class="lab">Domanda</div><p>Quale modello prevede meglio la soddisfazione, quanto è affidabile su
passeggeri nuovi e <b>su quali servizi conviene investire</b>?</p></div>
<div class="card"><div class="lab">Due strade</div><p><b>Strada 1</b>: tutte le 22 feature. <b>Strada 2</b>: solo le 4 feature
con il p-value più basso nel T-test. Stessa procedura, stesso seme, stesse griglie.</p></div>
</div></div>""")

# 3 — split e qualità
slide(head("Dati e split", "Prima divido, poi guardo",
           "I due file del dataset (train.csv e test.csv) li unisco e rifaccio io lo split, per controllare proporzione, "
           "stratificazione e seme. Tolgo <code>Unnamed: 0</code> e <code>id</code>: non descrivono il passeggero.") + """
<div class="body top"><div class="g23">
<table class="small"><thead><tr><th>Analisi</th><th>Su quale parte</th></tr></thead><tbody>
<tr><td class="k">Mancanti, duplicati</td><td>Tutto il dataset, solo conteggi</td></tr>
<tr><td class="k">Bilanciamento</td><td>Train e test: verifica dello split stratificato</td></tr>
<tr><td class="k">Distribuzioni, outlier, correlazioni, feature selection</td><td><b>Solo train</b>: sono scelte di modellazione</td></tr>
<tr><td class="k">Imputazione e StandardScaler</td><td><b>Fit sul train</b>, applicati al test; scaler dentro la Pipeline, quindi rifatto in ogni fold</td></tr>
<tr><td class="k">Spot check e grid search</td><td><b>Solo train</b>, 5-fold CV stratificata</td></tr>
<tr><td class="k">Valutazione finale</td><td><b>Solo test</b></td></tr>
</tbody></table>
<div>
<div class="kpirow" style="grid-template-columns:repeat(2,1fr)">
<div class="kpi"><div class="num">129.880</div><div class="numlab">passeggeri · 22 feature</div></div>
<div class="kpi"><div class="num">0</div><div class="numlab">righe duplicate · righe eliminate</div></div>
</div>
<div class="card"><div class="lab">Valori mancanti</div><p>Solo <b>Arrival Delay</b>, 0,3%. Indipendente dal target (χ², p = 0,79) e uguale in ogni classe (0,3%): la tratto come casuale.
Imputo con la <b>mediana del train</b> (0 minuti): i ritardi sono molto asimmetrici e la media sarebbe spinta dai pochi voli con ore di ritardo.</p></div>
<div class="card sandy" style="margin-top:12px"><div class="lab">Voto = 0</div><p>Non è un voto (scala 1–5) ma "non valutato": 5% per l'orario, 4% per la prenotazione online, 3% per il wifi. Lo tengo come livello a sé.</p></div>
</div></div></div>""", "tight")

# 4 — bilanciamento e categoriche
slide(head("EDA · Bilanciamento e categoriche", "57% non soddisfatti: lieve sbilanciamento, baseline da battere 56,6%") + f"""
<div class="body top"><div class="g23">
<div>{img('categoriche', 'width:100%')}
<ul class="plain" style="margin-top:12px">
<li><b>Classe</b> e <b>tipo di viaggio</b> separano nettamente: Business 69% di soddisfatti contro Eco 19%; lavoro 58% contro personale 10%.</li>
<li><b>Chi viaggia per motivi personali è insoddisfatto in ogni classe</b>, anche in Business (11%). In Eco è un quarto di tutti i passeggeri.</li>
<li>Genere: nessuna differenza.</li></ul></div>
<div>{img('bilanciamento', 'width:92%')}
<div class="card tint" style="margin-top:12px"><div class="lab">Come le tratto</div>
<p><b>Binarie</b> → 0/1: Gender, Customer Type, Type of Travel.<br><b>Class</b> → ordinale 0/1/2 (Eco &lt; Eco Plus &lt; Business):
l'ordine è naturale e un one-hot aggiungerebbe colonne senza vantaggio.</p></div>
<p class="numlab" style="margin-top:10px">Sbilanciamento lieve: nessun ribilanciamento, ma split e cross-validation <b>stratificati</b>.</p>
</div></div></div>""", "tight")

# 5 — voti
slide(head("EDA · Voti ai servizi", "Imbarco online, intrattenimento e sedile separano di più i soddisfatti",
           "Voto medio dei due gruppi per ciascuno dei 14 servizi, training set.") + f"""
<div class="body top"><div class="g23">
<div>{img('voti', 'width:100%')}</div>
<div><ul class="plain" style="margin-top:8px">
<li>Distanza massima: <b>imbarco online</b> (+1,4 punti), <b>intrattenimento</b> (+1,1), <b>comfort del sedile</b> (+0,9).</li>
<li>Distanza nulla per la <b>posizione del gate</b>, leggermente negativa per la <b>comodità dell'orario</b>: lì investire non sposta la soddisfazione.</li>
<li>La media però nasconde le relazioni non lineari. Il <b>wifi</b>, qui a metà classifica, diventa la seconda feature per il modello finale.</li>
</ul></div>
</div></div>""", "tight")

# 6 — outlier
slide(head("EDA · Outlier", "Outlier sì, errori no: tengo tutte le righe",
           "Cercati solo sulle 4 variabili continue: i voti sono su scala chiusa 0–5 e le categoriche sono codici.") + f"""
<div class="body top">{img('outlier', 'width:96%;margin:0 auto')}
<div class="g4" style="margin-top:14px">
<div class="card"><div class="lab">IQR</div><p>Età 0%, distanza 2%, ritardi <b>13–14%</b>: più della metà dei voli parte in orario, quindi già un'ora di ritardo è "fuori". Righe con almeno un outlier: <b>18%</b>.</p></div>
<div class="card"><div class="lab">z-score &gt; 3</div><p>Ritardi al <b>2%</b>. Ma lo z-score presuppone dati normali e i ritardi hanno asimmetria 6,8: vale solo Chebyshev (≤ 11% oltre 3 SD). È coda lunga, non errore.</p></div>
<div class="card"><div class="lab">Basati su modello</div><p>Isolation Forest segnala il <b>39%</b> delle righe, LOF lo <b>0,3%</b>: con 14 colonne di voti interi i due metodi non sono affidabili.</p></div>
<div class="card tint"><div class="lab">Decisione</div><p>Un ritardo di tre ore è reale ed è proprio il caso che interessa alla compagnia. Prova: Random Forest in CV <b>0,948</b> con gli outlier, <b>0,945</b> senza.</p></div>
</div></div>""", "tight")

# 7 — correlazione
slide(head("Correlazione e multicollinearità", "Nessuna correlazione uguale a 1, una coppia quasi collineare") + f"""
<div class="body top"><div class="g2">
<div>{img('correlazione', 'height:5.3in;width:auto')}</div>
<div>
<table class="small"><thead><tr><th>Coppia</th><th>r</th><th>VIF</th></tr></thead><tbody>
<tr><td class="k">Ritardo partenza · ritardo arrivo</td><td class="n now">0,96</td><td class="n now">12,5</td></tr>
<tr><td class="k">Wifi · prenotazione online</td><td class="n">0,72</td><td class="n">2,4–2,7</td></tr>
<tr><td class="k">Intrattenimento · pulizia</td><td class="n">0,69</td><td class="n">3,9 · 2,9</td></tr>
<tr><td class="k">Sedile · pulizia</td><td class="n">0,68</td><td class="n">2,4 · 2,9</td></tr>
</tbody></table>
<ul class="plain" style="margin-top:14px">
<li>I due ritardi superano la soglia VIF di 10: un volo che parte tardi arriva tardi. Tutte le altre feature hanno VIF &lt; 4.</li>
<li>Le altre correlazioni (0,6–0,7) legano servizi vicini: un "giudizio complessivo" sull'esperienza a bordo.</li>
<li>Per gli alberi la collinearità non riduce l'accuratezza; la logistica la uso per prevedere, non per leggere i coefficienti. Nella strada 1 tengo tutto.</li>
<li>Più correlate con il target: imbarco online 0,50, classe 0,49, tipo di viaggio 0,45.</li>
</ul></div>
</div></div>""", "tight")

# 8 — feature selection
slide(head("Selezione delle feature", "Tre test, tre feature in comune",
           "Chi² (dopo MinMaxScaler, vuole valori ≥ 0), Mutual Information (vede anche relazioni non lineari) e T-test di Welch, sul training set.") + f"""
<div class="body top"><div class="g23">
<div>{img('feature_selection', 'width:100%')}</div>
<div>
<table class="small"><thead><tr><th>Test</th><th>Top 4</th></tr></thead><tbody>
<tr><td class="k">T-test</td><td>Online boarding, Class, Type of Travel, <b>Inflight entertainment</b></td></tr>
<tr><td class="k">Chi²</td><td>Class, Type of Travel, Online boarding, <b>Seat comfort</b></td></tr>
<tr><td class="k">Mutual Information</td><td>Online boarding, <b>Inflight wifi</b>, Class, Type of Travel</td></tr>
</tbody></table>
<div class="card sandy" style="margin-top:12px"><div class="lab">Il T-test da solo non seleziona</div>
<p>Con 100 mila righe <b>21 feature su 22</b> hanno p &lt; 0,05 (anche con Bonferroni), 17 con p arrotondato a 0. Le 4 con il p-value più basso (|t| più alto) formano la <b>strada 2</b>.</p></div>
<div class="card tint" style="margin-top:10px"><div class="lab">Il controllo: effect size</div>
<p>Per ogni feature il test adatto al tipo di dato e un effetto che non cresce con n: V di Cramér (categoriche), rank-biserial (voti), d di Cohen (continue).
Imbarco online d = 1,17, <b>significativo e rilevante</b>; ritardo in partenza d = −0,10, <b>significativo ma irrilevante</b>; gate ≈ 0. L'ordine conferma la strada 2.</p></div>
</div></div></div>""", "tight")

# 9 — metriche
slide(head("Scelta della metrica", "Accuracy come metro, le altre come controllo",
           "Positivo = soddisfatto. Ogni previsione cade in una casella della matrice di confusione: TP, TN, FP, FN.") + """
<div class="body"><div class="g23">
<table><thead><tr><th>Metrica</th><th>Formula</th><th>Risponde a</th></tr></thead><tbody>
<tr><td class="k">Accuracy</td><td class="n">(TP+TN) / totale</td><td>Quante previsioni sono corrette?</td></tr>
<tr><td class="k">Precision</td><td class="n">TP / (TP+FP)</td><td>Fra quelli indicati come soddisfatti, quanti lo sono?</td></tr>
<tr><td class="k">Recall</td><td class="n">TP / (TP+FN)</td><td>Fra i soddisfatti veri, quanti ne trovo?</td></tr>
<tr><td class="k">Specificity</td><td class="n">TN / (TN+FP)</td><td>Fra i non soddisfatti veri, quanti ne riconosco?</td></tr>
<tr><td class="k">F1-score</td><td class="n">2·P·R / (P+R)</td><td>Precision e recall sono alte entrambe?</td></tr>
<tr><td class="k">ROC-AUC</td><td class="n">area sotto la ROC</td><td>Separa bene le classi, a qualunque soglia? (0,5 = caso)</td></tr>
</tbody></table>
<div>
<div class="card tint"><div class="lab">Perché l'accuracy va bene qui</div>
<p>Sbilanciamento lieve (57/43) e due errori con costi simili: in entrambi sbaglio la diagnosi del passeggero.</p></div>
<div class="card" style="margin-top:12px"><div class="lab">Il controllo</div>
<p>Sul modello finale riporto tutte le metriche, per escludere che l'accuracy nasconda un errore concentrato su una classe.
La <b>specificity</b> è la più utile per la compagnia: misura quanti passeggeri da recuperare il modello riconosce.</p></div>
<div class="kpi" style="margin-top:12px"><div class="num">56,6%</div><div class="numlab">baseline: rispondere sempre "non soddisfatto"</div></div>
</div></div></div>""")

# 10 — strada 1
slide(head("Strada 1 · Tutte le 22 feature", "Gli alberi vincono lo spot check, la grid search li rifinisce",
           "Sei modelli con iperparametri di default, StandardScaler in Pipeline, 5-fold cross-validation stratificata.") + f"""
<div class="body top"><div class="g2">
<div>{img('spot_strada1', 'width:100%')}</div>
<div>
<table class="small"><thead><tr><th>Grid search</th><th>Migliori iperparametri</th><th>Acc. CV</th></tr></thead><tbody>
<tr><td class="k">Random Forest<br><span class="numlab">16 combinazioni</span></td><td>n_estimators 300, max_depth 20, max_features 0,5, min_samples_leaf 1</td><td class="n tgt">96,44%</td></tr>
<tr><td class="k">Decision Tree<br><span class="numlab">30 combinazioni</span></td><td>criterion entropy, max_depth 16, min_samples_leaf 1</td><td class="n">95,38%</td></tr>
</tbody></table>
<ul class="plain" style="margin-top:14px">
<li>Random Forest (bagging di alberi) è il migliore già con i default: 96,2%.</li>
<li>AdaBoost (boosting di alberi a un livello) si ferma al 91,3%: con i default usa ceppi troppo semplici per le interazioni fra servizi.</li>
<li>Logistica e Naive Bayes, lineari o con ipotesi di indipendenza, restano sotto l'88%.</li>
</ul></div>
</div></div>""", "tight")

# 11 — strada 2
slide(head("Strada 2 · Le 4 feature del T-test", "Con 4 feature tutti i modelli flessibili si fermano all'87%",
           "Online boarding, Class, Type of Travel, Inflight entertainment. Stessa procedura della strada 1.") + f"""
<div class="body top"><div class="g2">
<div>{img('spot_strada2', 'width:100%')}</div>
<div>
<table class="small"><thead><tr><th>Grid search</th><th>Migliori iperparametri</th><th>Acc. CV</th></tr></thead><tbody>
<tr><td class="k">Random Forest</td><td>n_estimators 100, max_depth None, max_features sqrt</td><td class="n">86,94%</td></tr>
<tr><td class="k">Decision Tree</td><td>criterion gini, max_depth 8</td><td class="n">86,93%</td></tr>
</tbody></table>
<div class="card sandy" style="margin-top:14px"><div class="lab">Il tetto è nei dati, non nel modello</div>
<p>Le 4 feature sono discrete: nel train formano solo <b>185 profili</b> di passeggero distinti. Passeggeri con lo stesso profilo ma esito
diverso non si possono separare: l'accuracy massima possibile sul train è <b>87,0%</b>, e i due modelli ci arrivano.
La grid search non può migliorare nulla.</p></div>
</div>
</div></div>""", "tight")

# 12 — confronto
CONF = [
    ("1 · tutte", "Random Forest", "96,44%", "96,35%", "97,4%", "94,1%", "98,1%", "95,7%", "0,995", True),
    ("1 · tutte", "Decision Tree", "95,38%", "95,47%", "95,5%", "94,0%", "96,6%", "94,7%", "0,977", False),
    ("2 · 4 feature", "Random Forest", "86,94%", "86,68%", "88,5%", "79,7%", "92,0%", "83,9%", "0,938", False),
    ("2 · 4 feature", "Decision Tree", "86,93%", "86,68%", "88,5%", "79,7%", "92,0%", "83,9%", "0,938", False),
]
righe = "".join(
    f'<tr><td>{s}</td><td class="k">{m}{" ✔" if w else ""}</td>' +
    "".join(f'<td class="n{" tgt" if w else ""}">{v}</td>' for v in vals) + "</tr>"
    for s, m, *vals, w in CONF)
slide(head("Valutazione sul test set", "Strada 1, Random Forest: 96,4% su 25.976 passeggeri mai visti",
           "I quattro modelli ottimizzati, riaddestrati su tutto il train e valutati una sola volta sul test.") + f"""
<div class="body top">
<table class="small"><thead><tr><th>Strada</th><th>Modello</th><th>Acc. CV</th><th>Accuracy test</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1</th><th>ROC-AUC</th></tr></thead>
<tbody>{righe}</tbody></table>
<div class="g2" style="margin-top:16px">
<div>{img('confronto_strade', 'width:100%')}</div>
<ul class="plain" style="margin-top:6px">
<li>Scelgo il modello sull'accuracy in <b>CV</b>, non sul test. Test e CV coincidono (96,35% contro 96,44%): <b>nessun overfitting</b>. IC 95% sul test: <b>96,1–96,6%</b>.</li>
<li><b>McNemar</b> (confronto appaiato sugli stessi passeggeri): RF meglio del Decision Tree, 419 contro 190 passeggeri indovinati solo da uno dei due, p &lt; 0,001.</li>
<li>La strada 2 perde quasi <b>10 punti</b>: un errore ogni 8 passeggeri invece di uno ogni 27.</li>
<li>Nella strada 2 Random Forest e Decision Tree fanno le <b>stesse identiche previsioni</b> (zero passeggeri discordanti): hanno toccato il tetto.</li>
<li>Il T-test guarda una feature alla volta: non vede quanto aggiungono wifi, sedile e pulizia insieme alle prime quattro.</li>
</ul></div></div>""", "tight")

# 13 — modello finale
slide(head("Il modello finale", "Random Forest, strada 1: errori pochi e bilanciati") + f"""
<div class="body top">{img('finale_confusione_roc', 'width:84%;margin:0 auto')}
<div class="g3" style="margin-top:14px">
<div class="card"><div class="lab">Non soddisfatti</div><p>Riconosciuti <b>14.410 su 14.690</b> (specificity 98,1%): sono i passeggeri da recuperare.</p></div>
<div class="card"><div class="lab">Soddisfatti</div><p>Riconosciuti <b>10.618 su 11.286</b> (recall 94,1%). L'errore più frequente è un soddisfatto previsto come non soddisfatto: errore prudente.</p></div>
<div class="card tint"><div class="lab">ROC-AUC 0,995</div><p>Contro 0,938 della strada 2: il modello separa le classi bene a qualunque soglia di decisione.</p></div>
</div></div>""", "tight")

# 14 — cosa guida
slide(head("Cosa guida la soddisfazione", "Imbarco online, wifi e tipo di viaggio: il nucleo stabile",
           "Permutation importance sul test set (quanto cala l'accuracy se mescolo una feature), confrontata con l'importanza interna della Random Forest.") + f"""
<div class="body top"><div class="g2">
<div>{img('importanza', 'width:94%')}</div>
<div>{img('wifi', 'width:100%')}
<ul class="plain" style="margin-top:10px">
<li>Le due misure non danno lo stesso ordine (permutation: viaggio, wifi, cliente, imbarco; interna: imbarco, wifi, viaggio, classe): mescolando una feature correlata con altre, il calo di accuracy ne sottostima il peso. In cima con entrambe: <b>imbarco online, wifi, tipo di viaggio</b>.</li>
<li>Il wifi ha un <b>effetto a soglia</b>: con voto 1–3 è soddisfatto un passeggero su quattro, con 4 il 60%, con 5 il 99%.</li>
<li>Per questo il T-test (differenza di medie) lo mette a metà classifica, e la Mutual Information al secondo posto.</li>
</ul></div>
</div></div>""", "tight")

# 15 — raccomandazioni
slide(head("Cosa dice il modello alla compagnia", "Quattro leve, in ordine di impatto") + """
<div class="body"><div class="g4">
<div class="card tint"><div class="lab">1 · Wifi eccellente</div><h3>Puntare al 5, non al 3</h3>
<p>Un miglioramento parziale non sposta nulla: la soddisfazione sale solo con un voto 4–5. È la prima leva fra i servizi.</p></div>
<div class="card"><div class="lab">2 · Digitale</div><h3>Imbarco e prenotazione online</h3>
<p>Con il wifi, i servizi con la distanza più netta fra soddisfatti e non. Leve a basso impatto ambientale: migliorano l'esperienza senza aggiungere peso o consumi al volo.</p></div>
<div class="card sandy"><div class="lab">3 · Viaggio personale</div><h3>Un prodotto per chi non viaggia per lavoro</h3>
<p>Soddisfatto circa 1 su 10 in ogni classe, Business compresa. Solo in Eco è un quarto dei passeggeri: il segmento dove ogni miglioramento rende di più.</p></div>
<div class="card"><div class="lab">4 · Fedeltà</div><h3>Recuperare i clienti non fedeli</h3>
<p>Sono soddisfatti la metà delle volte rispetto ai fedeli (24% contro 48%).</p></div>
</div>
<p class="quote" style="margin-top:26px">Ritardi, posizione del gate e orario contano poco per la soddisfazione dichiarata:
il giudizio si decide a bordo e nei servizi digitali.</p>
</div>""")

# 16 — limiti e metodo
slide(head("Limiti e metodo", "Cosa non si può concludere, e perché ho scelto questi metodi") + """
<div class="body top"><div class="g2">
<div class="card"><div class="lab">Limiti</div><ul>
<li>Voti e giudizio finale vengono dallo <b>stesso questionario</b>: chi è soddisfatto tende a votare alto. Il modello serve a capire cosa pesa, non a prevedere prima del volo.</li>
<li>Associazioni, non effetti causali: che un wifi migliore aumenti la soddisfazione va verificato con un test (wifi gratuito su alcune rotte).</li>
<li>"Neutrale" e "insoddisfatto" sono la stessa classe: delusi e indifferenti non si distinguono.</li>
<li>Il 3% con wifi "non valutato" è soddisfatto quasi al 100%: un possibile artefatto del dataset, che il modello sfrutta.</li>
<li>Studio osservazionale, campionamento ignoto: p-value e intervalli sono misure di precisione indicative. Mancano rotte, date, prezzo.</li></ul></div>
<table class="small"><thead><tr><th>Scelta</th><th>Perché</th></tr></thead><tbody>
<tr><td>Split 80/20 stratificato prima dell'EDA</td><td>Il test deve restare "nuovo" fino alla fine</td></tr>
<tr><td>Imputazione con la mediana del train</td><td>Ritardi asimmetrici; nessun dato del test usato per stimarla</td></tr>
<tr><td>Nessun outlier eliminato</td><td>Sono ritardi reali; senza, l'accuracy non migliora</td></tr>
<tr><td>StandardScaler dentro la Pipeline</td><td>Stimato in ogni fold solo sulla parte di addestramento</td></tr>
<tr><td>Effect size accanto al p-value</td><td>Con 100 mila righe quasi tutto è "significativo"</td></tr>
<tr><td>Modello scelto in CV, McNemar sul test</td><td>Il test non guida la scelta; confronto appaiato sugli stessi passeggeri</td></tr>
<tr><td>Due misure di importanza</td><td>Le feature correlate ingannano la permutation importance</td></tr>
</tbody></table>
</div></div>""", "tight")

# 17 — materiali
slide(head("Materiali", "Link del progetto") + f"""
<div class="body"><table><thead><tr><th>Materiale</th><th>Dove</th></tr></thead><tbody>
<tr><td class="k">Notebook (.ipynb)</td><td>{nblink('Cartella ProgettoFinaleDS')} — Progetto_Finale_DS.ipynb (già eseguito) e src/eda_toolkit, la libreria usata per l'EDA</td></tr>
<tr><td class="k">Dataset</td><td><a href="{DATASET_URL}">Dataset pubblico su Kaggle</a> — train.csv e test.csv, 129.880 passeggeri, 25 colonne</td></tr>
</tbody></table>
<p class="quote" style="margin-top:30px">Con tutte le informazioni il modello sbaglia un passeggero su 27. La leva più forte per la compagnia
è un wifi eccellente, seguita da un'offerta pensata per chi viaggia per motivi personali.</p>
</div>""")

total = sum(1 for s in slides if s[2])
html = []
k = 0
for body, cls, num in slides:
    pg = ""
    if num:
        k += 1
        pg = f'<div class="brandmark">{AUTRICE} · Progetto Finale Data Science</div><div class="pagenum">{k + 1:02d}</div>'
    html.append(f'<section class="slide {cls}">{body}{pg}</section>')

out = HERE / "deck.html"
out.write_text(f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<title>Progetto Finale Data Science di {AUTRICE}</title><link rel="stylesheet" href="slides.css"></head>
<body>{''.join(html)}</body></html>""", encoding="utf-8")
print("scritto", out, len(slides), "slide")
