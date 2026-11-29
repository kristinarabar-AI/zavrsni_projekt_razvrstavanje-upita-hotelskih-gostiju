# Automatsko razvrstavanje upita hotelskih gostiju po temi

Završni projekt | AI centar Lipik | Stručnjak/inja za umjetnu inteligenciju (NLP)
Autorica: Kristina Rabar Lukež

## Problem
Hoteli i iznajmljivači svakodnevno primaju velik broj upita gostiju (prijava i odjava, parking, kućni ljubimci, otkazivanje, povrat novca, prigovori). Osoblje ih ručno čita i prosljeđuje odgovornoj osobi, što usporava odgovor, a u sezoni dovodi do zagušenja.

## Cilj
Prototip sustava koji upit gosta automatski svrstava u jednu od 16 tematskih kategorija i predlaže odjel kojem se upit prosljeđuje, kao temelj za brže usmjeravanje upita i kasniju automatizaciju odgovora.

## Podaci
**Bitext Hospitality LLM Chatbot Training Dataset** (Hugging Face, licenca CDLA-Sharing 1.0)
https://huggingface.co/datasets/bitext/Bitext-hospitality-llm-chatbot-training-dataset

* 25.000 sintetičkih upita gostiju na engleskom jeziku, 16 kategorija (25 namjera)
* korišteni stupci: `instruction` (tekst upita) i `category` (kategorija); stupac `response` nije korišten jer odgovor u trenutku primitka poruke još ne postoji
* skup se učitava izravno s Hugging Facea unutar bilježnice i nije spremljen u repozitorij
* nema nedostajućih vrijednosti ni proturječnih zapisa; uklonjeno je 5 duplikata, pa ostaje **24.995 upita**
* skup je neuravnotežen: HOTEL 32 % (objedinjuje 8 namjera), CONTACT i FEEDBACK po 8 %, ostalih 13 kategorija po 4 %
* upiti su kratki (medijan oko 12 riječi), a oko polovice sadrži pravopisne pogreške, kolokvijalni ili uvredljiv jezik

**Vlastiti primjeri** (`vlastiti_primjeri.csv`): 22 poruke koje sam napisala na temelju iskustva s porukama gostiju (standardne poruke, pravopisne pogreške i sleng, dvije teme u jednoj poruci, poruke na hrvatskom i njemačkom, vrlo kratke poruke, poruka izvan opsega). Nisu dio izvornog skupa i služe za provjeru ponašanja modela izvan skupa podataka.

## Postupak
1. **Analiza podataka:** raspodjela po kategorijama i namjerama, duljina teksta, jezične varijacije, duplikati i proturječni zapisi
2. **Predobrada (NLTK):** tokenizacija, mala slova, uklanjanje interpunkcije i stop riječi, lematizacija imenica i glagola. Predobrada je prilagođena domeni: zadržane su negacije (*not*) te riječi *in* i *out*, a crtica se zamjenjuje razmakom (*check-out* → *check out*), jer bi se inače izgubila razlika između CHECK_IN i CHECK_OUT
3. **Numerička reprezentacija:** Bag-of-Words i TF-IDF, unigrami i unigrami + bigrami; stratificirana podjela 70 / 15 / 15 (17.496 / 3.749 / 3.750 upita)
4. **Klasifikacija (scikit-learn):** Naive Bayes, logistička regresija, Random Forest i KNN na sve četiri reprezentacije (16 kombinacija); podešavanje osnovnih parametara (`alpha`, `C`, `n_estimators`, `n_neighbors`) na validacijskom skupu
5. **Zero-shot Transformer (Hugging Face):** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, višejezični model bez vlastitog treniranja, kao usporedba s klasičnim modelima
6. **Vrednovanje:** točnost, preciznost, odziv, F1 (macro), matrica zabune, analiza kategorija koje se miješaju i pogrešno razvrstanih upita
7. **Vlastiti primjeri** izvan skupa podataka, za oba pristupa
8. **Demonstracija:** funkcija `razvrstaj_upit()` s pragom sigurnosti 0,60 i prijedlogom odjela

## Rezultati

### Usporedba modela (validacijski skup, Macro F1)
| Model | BoW (1,1) | BoW (1,2) | TF-IDF (1,1) | TF-IDF (1,2) |
|---|---|---|---|---|
| Logistička regresija | 0,991 | **0,994** | 0,992 | 0,992 |
| Random Forest | 0,990 | 0,990 | 0,991 | 0,991 |
| Naive Bayes | 0,985 | 0,986 | 0,974 | 0,990 |
| KNN | 0,965 | 0,949 | 0,961 | 0,974 |

Odabrani model: **logistička regresija (C = 1) na BoW (1,2) reprezentaciji**. KNN je najslabiji i najsporiji u predikciji jer svaki upit uspoređuje sa svim upitima iz treninga.

### Konačni model na testnom skupu (3.750 upita)
| Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|
| 0,9939 | 0,9976 | 0,9914 | **0,9944** |

* Rezultat je jednak validacijskom (0,994), pa model nije prenaučen.
* Pogrešno je razvrstano 23 upita; 19 od njih završava u kategoriji HOTEL (najviše BILLING → HOTEL, 7 upita).
* Uzrok gotovo svih pogrešaka je pravopisna pogreška u ključnoj riječi (*invoicds*, *transder*, *mwnu*): riječ nije u vokabularu, pa model bira najveću kategoriju.
* CHECK_IN i CHECK_OUT se ne miješaju nijednom, što potvrđuje prilagodbu predobrade.

### Klasični model i zero-shot Transformer (uzorak od 480 testnih upita)
| Pristup | Accuracy | Macro F1 | ms po upitu | Treba označene podatke |
|---|---|---|---|---|
| Logistička regresija, BoW (1,2) | 0,992 | 0,992 | 0,015 | da |
| Zero-shot Transformer (mDeBERTa, T4 GPU) | 0,758 | 0,758 | 31,2 | ne |

* Zero-shot je oko 2.000 puta sporiji; na CPU-u ista obrada nije završila ni nakon sat vremena, a na T4 GPU-u trajala je 15 s.
* Rezultat zero-shota jako ovisi o opisu kategorija: promjenom opisa SHUTTLE_SERVICE („shuttle or airport transfer” → „a transfer or shuttle from the airport or station”) F1 te kategorije porastao je s 0,18 na 0,67, a ukupni Macro F1 s 0,722 na 0,758.
* Zero-shot ljute poruke s psovkama često svrstava u FEEDBACK, jer reagira na ton poruke, a ne samo na temu.

### Vlastiti primjeri (21 ocjenjiva poruka)
| Vrsta testa | Klasični model | Zero-shot |
|---|---|---|
| standardna | 4/7 | 6/7 |
| pravopisne pogreške / sleng | 2/4 | 3/4 |
| dvije teme | 3/4 | 4/4 |
| hrvatski / njemački | 1/4 | 4/4 |
| vrlo kratka | 2/2 | 1/2 |
| **ukupno** | **12/21 (57 %)** | **18/21 (86 %)** |

Na porukama napisanima drugačije od skupa za treniranje odnos se obrće. Klasični model prepoznaje samo riječi koje je vidio u treningu; poruke bez poznatih riječi svrstava u HOTEL sa sigurnošću 0,24. Višejezični Transformer razumije značenje i točno razvrstava sve poruke na hrvatskom i njemačkom. Na temelju ovih primjera prag sigurnosti postavljen je na 0,60: nesigurne poruke i poruke izvan opsega prosljeđuju se osoblju na ručnu obradu.

Grafovi i tablice nalaze se u mapi `rezultati/` (raspodjela kategorija, usporedba modela, podešavanje parametara, matrica zabune, pogrešno razvrstani upiti, najvažnije riječi po kategorijama, rezultati vlastitih primjera).

## Ograničenja
* Bitext je sintetički skup na engleskom jeziku; klasični model slabo generalizira na stvarne poruke drugačijeg rječnika (*deposit*, *wedding reception*, *money back*).
* Pravopisna pogreška u ključnoj riječi dovodi do pogreške, ponekad i uz visoku sigurnost modela.
* Svaka poruka dobiva samo jednu kategoriju, a gosti često pitaju više stvari odjednom.
* Skup sadrži pristranosti (riječ *madrid* među najvažnijima za HOTEL), a kategorija FEEDBACK ne sadrži zahvale gostiju.

## Moguća unaprjeđenja
* N-grami znakova (`TfidfVectorizer(analyzer="char_wb")`) za otpornost na pravopisne pogreške
* Hibridni pristup: klasični model za poruke s visokom sigurnošću, zero-shot za nesigurne (na vlastitim primjerima 18/21 točnih uz brzu obradu većine poruka)
* Prikupljanje i označavanje stvarnih, anonimiziranih poruka gostiju na hrvatskom, engleskom i njemačkom
* Višeoznačna klasifikacija (više kategorija po poruci)
* Sentence embeddings (npr. `all-MiniLM-L6-v2`) + logistička regresija

## Struktura repozitorija
```
├── zavrsni_projekt_razvrstavanje_upitafinalno.ipynb   # cijeli postupak s rezultatima (Google Colab)
├── demo_razvrstavanje_upita.ipynb                     # demonstracija: učitava model i razvrstava poruke
├── vlastiti_primjeri.csv                              # 22 vlastite testne poruke
├── Zavrsni_projekt_prezentacija.pptx                  # prezentacija (PowerPoint)
├── Zavrsni_projekt_prezentacija.pdf                   # prezentacija (PDF)
├── requirements.txt
├── README.md
└── rezultati/                                         # grafovi, tablice i spremljeni model (0,6 MB)
    └── model_razvrstavanje_upita.joblib
```

## Pokretanje

**Demonstracija (bez treniranja, oko 30 sekundi):**
1. Otvorite `demo_razvrstavanje_upita.ipynb` u Google Colabu (File → Upload notebook).
2. Runtime → Run all; kada se pojavi gumb za odabir datoteke, učitajte `rezultati/model_razvrstavanje_upita.joblib`.
3. U zadnjoj ćeliji upisujte poruke gostiju; prazan unos završava demonstraciju.

**Cijeli postupak:**
1. Otvorite `zavrsni_projekt_razvrstavanje_upitafinalno.ipynb` u Google Colabu.
2. Runtime → Change runtime type → **T4 GPU** (potrebno za korak 5; ostatak radi i na CPU-u).
3. Runtime → Run all. Kada se pojavi gumb za odabir datoteke, učitajte `vlastiti_primjeri.csv`.

Model je spremljen sa scikit-learn 1.6.1 (verzija u Google Colabu u trenutku izrade); za lokalno učitavanje preporučuje se ista verzija (`requirements.txt`).
