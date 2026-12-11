# Controllo di formazione e navigazione di un sistema multi-agente

**Simulazione planare con dinamica a singolo integratore, formazione poligonale regolare rigida con $N\geq3$ agenti, attrazione al goal mediante funzione di Huber e campi di potenziale artificiali per ostacoli statici e mobili.**

Il progetto studia l'interazione fra tre obiettivi di controllo: mantenimento delle distanze relative, navigazione verso un obiettivo e repulsione dagli ostacoli. La navigazione può guidare **il baricentro** con un comando comune oppure seguire uno schema **leader–follower** in cui solo il leader conosce il goal. Gli esperimenti mostrano sia il comportamento nominale sia deformazioni della formazione ed equilibri indesiderati.

Per gli ostacoli mobili il progetto implementa un **controllo repulsivo predittivo**: conoscendo la velocità costante di ciascun ostacolo, vengono valutate la distanza attuale e quelle predette lungo un orizzonte temporale finito, selezionando per ciascun ostacolo la distanza minima (ponendo l'orizzonte a zero si recupera la baseline puramente reattiva).

## Indice

- [1. Risultati sperimentali](#1-risultati-sperimentali)
- [2. Esplorazione interattiva](#2-esplorazione-interattiva)
- [3. Installazione e avvio](#3-installazione-e-avvio)
- [4. Modello matematico](#4-modello-matematico)
- [5. Formazione e leggi di controllo](#5-formazione-e-leggi-di-controllo)
- [6. Scenari e parametri](#6-scenari-e-parametri)
- [7. Architettura e dati registrati](#7-architettura-e-dati-registrati)
- [8. Verifica e interpretazione dei risultati](#8-verifica-e-interpretazione-dei-risultati)
- [9. Limiti e sviluppi futuri](#9-limiti-e-sviluppi-futuri)

## 1. Risultati sperimentali

### Navigazione con ostacoli mobili

Nell'esempio illustrato, tre agenti (configurazione predefinita $N=3$) raggiungono la formazione desiderata e successivamente navigano verso un goal. Due ostacoli percorrono traiettorie rettilinee con condizioni iniziali e velocità estratte casualmente. Tutti gli scenari accettano anche $N\gt3$ tramite `--agent-count`.

[![Traiettorie degli agenti e di due ostacoli mobili durante la navigazione](docs/results/dynamic_navigation_trajectories.png)](docs/results/dynamic_navigation_trajectories.png)

*Figura 1 — Le croci identificano le posizioni iniziali degli agenti; i punti colorati quelle finali. Il triangolo tratteggiato rappresenta la formazione finale, la stella rossa il goal e i dischi grigi gli ostacoli alla fine della simulazione. Le tracce grigie descrivono il loro moto, non la presenza di ostacoli fissi lungo l'intero percorso.*

[![Potenziali di formazione, navigazione e repulsione in scala logaritmica](docs/results/dynamic_navigation_potentials.png)](docs/results/dynamic_navigation_potentials.png)

*Figura 2 — La repulsione provoca una deformazione transitoria della formazione. All'allontanarsi degli ostacoli, il contributo repulsivo si annulla e il potenziale di formazione torna a valori prossimi alla precisione numerica. Il potenziale del goal è la Huber standard: è lineare lontano dal target e quadratico vicino.*

**Riproduzione dell'esperimento illustrato:**

```bash
.venv/bin/python main.py \
  --experiment dynamic-navigation \
  --moving-obstacle-count 2 \
  --seed 42 --dt 0.01 --duration 30 \
  --save docs/results/dynamic_navigation.png \
  --export-html docs/interactive/dynamic_navigation.html
```

La navigazione si attiva a **0.98 s** e a 30 s il baricentro è ancora a **7.56 m** dal goal. Questa prova breve mostra l'evitamento, non l'arrivo: con la Huber standard il solo contributo baricentrico, lontano dal goal, vale $0.05/3\approx0.017\,\mathrm{m/s}$. Nello stesso scenario, con `--duration 540 --dt 0.05`, il baricentro entra nella regione di arrivo a **477.45 s**.

### Confronto reattivo–predittivo

È disponibile un [report riproducibile con dati completi e grafici](docs/results/avoidance_comparison/report.md). A parità di seed 42, $N=3$, due ostacoli, durata 30 s e passo 0.01 s:

| Scenario | Clearance minima reattivo [m] | Clearance minima predittivo [m] |
|---|---:|---:|
| Formazione senza goal | 0.4625 | 0.6522 |
| Navigazione al goal | 1.4223 | 1.4359 |

Nel caso con goal, la prima repulsione si attiva a **2.55 s** per il reattivo e a **1.10 s** per il predittivo. Nessuno dei due arriva entro i 30 s del confronto. Non sono stati osservati frame di contatto agente–ostacolo; non è una garanzia di sicurezza continua né una valutazione statistica su più seed.

```bash
.venv/bin/python -m mas_formation.experiments.compare_avoidance
```

Il comando non apre finestre: salva configurazione e versioni, metriche JSON/CSV, curve temporali, traiettorie NPZ e figure in `docs/results/avoidance_comparison/`. Il report indica i parametri e le definizioni delle metriche.

### Navigazione leader-follower con ostacoli misti

Esecuzioni con `seed=42`, passo `0.01 s`, durata `35 s`, un ostacolo fisso e uno mobile, orizzonte predittivo `1.5 s`. Nessuna raggiunge entro i 35 s la tolleranza al goal di `0.1 m`, misurata sul **leader**.

| Agenti | Partenza | Errore massimo iniziale sugli archi [m] | Inizio navigazione [s] | Distanza finale leader–goal [m] | Clearance minima campionata [m] |
|---:|---|---:|---:|---:|---:|
| 3 | In formazione | ≈ 0 | 0.00 | 6.410 | 1.3157 |
| 3 | Perturbata (`--form-up`) | 0.619 | 0.25 | 6.510 | 1.0712 |
| 5 | In formazione | ≈ 0 | 0.00 | 6.335 | 1.5493 |
| 5 | Perturbata (`--form-up`) | 0.865 | 0.71 | 6.609 | 0.5408 |

Nelle prove con `--form-up`, al momento dell'attivazione tutti gli errori sugli archi sono entro **1 cm**. Questi sono esempi riproducibili, non un confronto a parità di condizioni: geometria iniziale, goal e traiettorie degli ostacoli possono differire. La clearance è misurata sulle posizioni reali ai passi simulati e non garantisce assenza di collisioni tra i campioni.

```bash
# Triangolo già in formazione
.venv/bin/python main.py --experiment leader-follower --agent-count 3 \
  --seed 42 --duration 35 --no-plot --export-html outputs/leader_follower_3.html

# Triangolo che prima raggiunge la formazione
.venv/bin/python main.py --experiment leader-follower --agent-count 3 --form-up \
  --seed 42 --duration 35 --no-plot --export-html outputs/leader_follower_form_up_3.html
```

Per riprodurre le due prove col pentagono, sostituire `--agent-count 3` con `--agent-count 5` e cambiare il nome del file HTML. Aprire il file nel browser e usare lo slider nei primi istanti per osservare la fase di formazione.

### Altri scenari

Le figure seguenti sono generate con `seed=42`; passo e durata sono indicati nei comandi. Le immagini possono essere aperte singolarmente per esaminarne i dettagli.

<details>
<summary><strong>Formazione senza navigazione né ostacoli</strong></summary>

![Convergenza verso la formazione triangolare](docs/results/formation_trajectories.png)

![Decadimento del potenziale di formazione](docs/results/formation_potentials.png)

Il sistema converge verso un triangolo equilatero di lato 2 m. La posizione e l'orientamento assoluti non sono assegnati dal controllo a distanze.

```bash
.venv/bin/python main.py --experiment formation --seed 42 --duration 25 \
  --save docs/results/formation.png
```

</details>

<details>
<summary><strong>Navigazione con quattro ostacoli statici</strong></summary>

![Navigazione in presenza di quattro ostacoli fissi](docs/results/static_obstacles_trajectories.png)

![Potenziali con quattro ostacoli fissi](docs/results/static_obstacles_potentials.png)

In questa esecuzione la distanza finale dal goal è circa 5.35 m: il criterio di arrivo non è soddisfatto alla fine della simulazione. I residui dei potenziali evidenziano la competizione fra mantenimento della forma, attrazione e repulsione. Un andamento quasi costante suggerisce un equilibrio indesiderato; dimostrare che si tratti di un minimo locale richiede ulteriori verifiche del campo di controllo e della stabilità.

```bash
.venv/bin/python main.py --experiment static-obstacles --obstacle-count 4 \
  --seed 42 --dt 0.05 --duration 540 --save docs/results/static_obstacles.png
```

</details>

<details>
<summary><strong>Formazione senza goal perturbata da due ostacoli mobili</strong></summary>

![Formazione perturbata da ostacoli mobili senza goal](docs/results/moving_obstacles_trajectories.png)

![Potenziali durante la perturbazione della formazione](docs/results/moving_obstacles_potentials.png)

Gli agenti partono già in formazione e non ricevono un comando di navigazione. La repulsione può tuttavia traslare e ruotare il gruppo: non è previsto un vincolo che riporti il baricentro o l'orientamento al valore iniziale. Il recupero riguarda le distanze relative.

```bash
.venv/bin/python main.py --experiment moving-obstacles --moving-obstacle-count 2 \
  --seed 42 --duration 25 --save docs/results/moving_obstacles.png
```

</details>

### Grafici della presentazione APF

I [grafici vettoriali della presentazione](docs/results/presentation_apf/) si rigenerano con `.venv/bin/python scripts/build_presentation_apf_figures.py`. Le prove senza ostacoli usano un goal a 2 m e disattivano la tolleranza di arresto per mostrare entrambi i rami della Huber. La prova con ostacoli mobili prosegue per 570 s; il grafico spaziale mostra le tracce degli ostacoli nei primi 25 s, in cui avviene l'incontro.

## 2. Esplorazione interattiva

### 2.1 Pagina HTML con slider e riproduzione

È disponibile una [simulazione interattiva esportata in HTML](docs/interactive/dynamic_navigation.html), relativa all'esperimento delle Figure 1–2. La pagina include:

- slider su **tutti i timestep registrati**, senza ricampionamento;
- riproduzione e pausa, con velocità selezionabile;
- posizioni istantanee, storia delle traiettorie e archi della formazione;
- ostacoli mobili e comparsa del goal all'attivazione della navigazione;
- valori istantanei dei potenziali.

**GitHub non esegue JavaScript nel README né nella normale anteprima dei file HTML.** Il collegamento permette di individuare il documento nel repository: per usare lo slider, scaricare il file e aprirlo nel browser, oppure servirlo localmente:

```bash
.venv/bin/python -m http.server 8000 --directory docs
```

Aprire quindi <http://localhost:8000/interactive/dynamic_navigation.html>.

Per esportare una nuova simulazione senza aprire finestre grafiche:

```bash
.venv/bin/python main.py \
  --experiment dynamic-navigation --moving-obstacle-count 2 --seed 42 \
  --export-html outputs/simulation.html --no-plot
```

### 2.2 Slider nella finestra Matplotlib

È disponibile anche la visualizzazione interattiva locale:

```bash
.venv/bin/python main.py \
  --experiment dynamic-navigation --moving-obstacle-count 2 --seed 42 \
  --interactive
```

Questa modalità richiede un backend grafico interattivo di Matplotlib. Non genera un file HTML e non è una registrazione video: permette di esplorare gli stati già simulati mediante uno slider.

## 3. Installazione e avvio

### Requisiti

- Python **3.10 o superiore**;
- NumPy per il calcolo numerico;
- Matplotlib per grafici e slider locale;
- pytest per i test automatici.

Le dipendenze sono definite in `pyproject.toml`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

Su Windows, sostituire `.venv/bin/python` con `.venv\Scripts\python.exe`.

```bash
# Esperimento predefinito: navigazione con tre ostacoli statici
.venv/bin/python main.py --seed 42

# Opzioni disponibili
.venv/bin/python main.py --help

# Test
.venv/bin/python -m pytest -q
```

## 4. Modello matematico

Per una corretta lettura in editor locali è necessario un visualizzatore Markdown con supporto matematico.

### 4.1 Notazione e ipotesi

- $N\geq 3$: numero di agenti (default $N=3$); $M$: numero di ostacoli.
- $p_i\in\mathbb{R}^2$: posizione del centro dell'agente $i$.
- $q_j\in\mathbb{R}^2$: posizione del centro dell'ostacolo $j$.
- $r_i$ e $R_j$: raggi fisici, rispettivamente di agente e ostacolo.
- $u_i\in\mathbb{R}^2$: comando di velocità richiesto all'agente.
- $v_j\in\mathbb{R}^2$: velocità costante dell'ostacolo.
- $g\in\mathbb{R}^2$: goal del baricentro; $c$: baricentro del MAS.
- $d_{ij}$: distanza desiderata tra gli agenti collegati dall'arco $(i,j)$.

Si assumono posizioni note senza rumore, attuazione di velocità senza dinamica interna, comunicazione ideale e aggiornamento sincrono. La simulazione usa metri e secondi come unità di riferimento.

### 4.2 Dinamica degli agenti e saturazione

Il modello a singolo integratore è:

$$
\dot p_i(t)=\bar u_i(t), \qquad i=1,\ldots,N,
$$

dove il comando applicato $\bar u_i$ è ottenuto saturando il comando richiesto:

$$
\bar u_i=\mathrm{sat}_{u_{\max,i}}(u_i)=
\begin{cases}
u_i, & \lVert u_i\rVert\leq u_{\max,i},\\
u_{\max,i}\dfrac{u_i}{\lVert u_i\rVert}, & \lVert u_i\rVert\gt u_{\max,i}.
\end{cases}
$$

La velocità non è uno stato dinamico indipendente: coincide con il controllo applicato. In tutti gli esperimenti la velocità massima degli agenti è impostata a $3\,\mathrm{m/s}$.

### 4.3 Dinamica degli ostacoli

$$
\dot q_j(t)=v_j, \qquad q_j(t)=q_j(0)+t\,v_j.
$$

Il caso statico corrisponde a $v_j=0$. Negli scenari dinamici vengono estratte condizioni iniziali casuali, ma **direzione e velocità restano costanti durante ogni esecuzione**.

### 4.4 Discretizzazione e aggiornamento sincrono

Con passo temporale $\Delta t\gt 0$:

$$
\begin{aligned}
p_i[k+1]&=p_i[k]+\Delta t\,\bar u_i[k],\\
q_j[k+1]&=q_j[k]+\Delta t\,v_j.
\end{aligned}
$$

Tutti i comandi sono calcolati sullo stato al tempo $k$ prima di aggiornare le entità. La durata deve essere un multiplo intero di $\Delta t$. Un passo troppo grande può compromettere stabilità numerica e sicurezza, soprattutto vicino agli ostacoli.

## 5. Formazione e leggi di controllo

### 5.1 Grafo delle distanze e rigidità

La formazione regolare è definita dal grafo non orientato completo $K_N$, con $N\geq3$:

$$
\mathcal V=\{0,\ldots,N-1\}, \qquad
\mathcal E=\{(i,j):0\leq i\lt j\leq N-1\}, \qquad
\lvert\mathcal E\rvert=\frac{N(N-1)}{2}.
$$

Il grafo include lati e diagonali: imporre solo lati uguali non renderebbe rigido un quadrato o un poligono più grande. Nel caso originale $N=3$ si ottiene $K_3$.

I vincoli desiderati sono:

$$
\lVert p_i-p_j\rVert=d_{ij}, \qquad (i,j)\in\mathcal E.
$$

Per il caso triangolare, le tre distanze devono essere positive e soddisfare le disuguaglianze strette del triangolo:

$$
\begin{aligned}
d_{01}+d_{02}&\gt d_{12},\\
d_{01}+d_{12}&\gt d_{02},\\
d_{02}+d_{12}&\gt d_{01}.
\end{aligned}
$$

Una realizzazione piana non degenere con tutte le distanze assegnate è rigida. Per più di tre agenti, le sole disuguaglianze triangolari non garantiscono che distanze arbitrarie siano realizzabili nel piano: il costruttore regolare ricava invece le distanze da una geometria realizzabile per costruzione. I vincoli non assegnano posizione assoluta, orientamento o chiralità: configurazioni traslate, ruotate o riflesse soddisfano le stesse distanze.

```python
from mas_formation.models import TriangularFormation

formation = TriangularFormation.from_desired_distances(
    agent_ids=(0, 1, 2),
    desired_distances={(0, 1): 2.0, (0, 2): 2.0, (1, 2): 2.0},
)
```

Sono disponibili anche `equilateral(...)` e `from_reference_positions(...)`. In particolare, `TriangularFormation.equilateral(agent_ids, side_length=L)` accetta $N\geq 3$ agenti e un'unica lunghezza di lato $L$: per $N=3$ crea il triangolo equilatero di lato $L$, mentre per $N\gt 3$ genera il grafo completo $K_N$ del poligono regolare di $N$ lati uguali a $L$, assegnando alle diagonali le corrispondenti corde:

$$
d_{ij}=L\,\frac{\sin(\pi\Delta_{ij}/N)}{\sin(\pi/N)},
\qquad
\Delta_{ij}=\min(\lvert i-j\rvert,\,N-\lvert i-j\rvert).
$$

Gli indici $i,j$ nella formula delle corde rappresentano l'ordine ciclico dei vertici; gli identificativi possono essere interi distinti arbitrari. Il nome storico `TriangularFormation` è mantenuto per compatibilità, ma la stessa classe supporta i poligoni regolari. Solo i lati **perimetrali** hanno lunghezza $L$: le diagonali hanno lunghezze diverse.

```python
# Pentagono regolare: 5 lati da 2 m e le diagonali necessarie alla rigidità.
formation = TriangularFormation.equilateral(range(5), side_length=2.0)
```

### 5.2 Potenziale e controllo distribuito di formazione

Si definisce il potenziale quartico:

$$
V_f(p)=\frac{k_f}{4}\sum_{(i,j)\in\mathcal E}
\left(\lVert p_i-p_j\rVert^2-d_{ij}^2\right)^2.
$$

Ogni arco è contato una sola volta. Il comando locale è:

$$
\begin{aligned}
u_{f,i}&=-\nabla_{p_i}V_f\\
&=-k_f\sum_{j\in\mathcal N_i}
\left(\lVert p_i-p_j\rVert^2-d_{ij}^2\right)(p_i-p_j).
\end{aligned}
$$

Il controllo è attrattivo quando una distanza supera quella desiderata e repulsivo quando è inferiore. Per il calcolo locale servono soltanto posizione propria e posizioni dei vicini nel grafo.

Nel caso ideale continuo con il solo controllo di formazione, senza saturazione:

$$
\dot V_f=-\sum_{i=1}^N\lVert\nabla_{p_i}V_f\rVert^2\leq0.
$$

Questa proprietà non costituisce una dimostrazione di convergenza globale verso la formazione desiderata: possono esistere altri punti critici. Inoltre, la discretizzazione richiede una scelta appropriata del passo temporale.

### 5.3 Potenziale di navigazione del baricentro con funzione di Huber

Il baricentro e l'errore radiale rispetto al goal sono:

$$
c=\frac{1}{N}\sum_{i=1}^Np_i, \qquad e_g=\lVert c-g\rVert.
$$

Si introduce la funzione di Huber standard, con soglia $\delta_g\gt 0$:

$$
\mathcal H_{\delta_g}(e)=
\begin{cases}
\dfrac{1}{2}e^2, & 0\leq e\leq\delta_g,\\
\delta_g\left(e-\dfrac{\delta_g}{2}\right), & e\gt\delta_g.
\end{cases}
$$

Il potenziale è la Huber standard, **senza fattore moltiplicativo**:

$$
V_g(p)=\mathcal H_{\delta_g}(e_g).
$$

La derivata della Huber rispetto a $e_g\geq0$ vale $\min(e_g,\delta_g)$. Derivando rispetto a $p_i$ compare $1/N$ perché $c$ è una media. Prima di applicare il criterio di arrivo, il comando comune è:

$$
u_{g,i}=-\nabla_{p_i}V_g=
\begin{cases}
\dfrac{g-c}{N}, & e_g\leq\delta_g,\\
\dfrac{\delta_g}{N}\dfrac{g-c}{e_g}, & e_g\gt\delta_g.
\end{cases}
$$

Nel ramo lontano il modulo è $\delta_g/N$, costante; nel ramo vicino è $e_g/N$. Nel caso **leader–follower** si valuta la stessa Huber su $e_g=\lVert p_0-g\rVert$ e si deriva rispetto al solo $p_0$: non entra il fattore $1/N$, quindi il modulo lontano è $\delta_g$. I follower non ricevono questo termine.

La soglia Huber è $\delta_g=0.05\,\mathrm m$. Con la tolleranza di arrivo predefinita $\varepsilon_g=0.1\,\mathrm m$, il comando si azzera prima del ramo quadratico. Per i grafici della presentazione si usa invece `goal_tolerance=0.0` nell'API Python, per mostrare anche il tratto vicino al goal. Il solo comando baricentrico di navigazione non modifica le distanze relative, prima della saturazione, perché:

$$
u_{g,i}-u_{g,j}=0.
$$

La navigazione si attiva al primo istante $t_a$ in cui:

$$
\max_{(i,j)\in\mathcal E}
\lvert\lVert p_i-p_j\rVert-d_{ij}\rvert\leq\varepsilon_f.
$$

Il goal è costruito una sola volta:

$$
g=c(t_a)+D_g\begin{bmatrix}\cos\theta\\\sin\theta\end{bmatrix},
\qquad \theta\sim\mathcal U([0,2\pi)).
$$

Negli esperimenti con ostacoli l'angolo viene estratto prima dell'avvio per costruire scenari di interazione significativi; le coordinate del goal sono comunque fissate rispetto al baricentro al momento dell'attivazione.

Dopo l'attivazione, la navigazione non viene nuovamente disabilitata se la formazione si deforma. Il termine attrattivo si annulla quando:

$$
\lVert c-g\rVert\leq\varepsilon_g.
$$

Il controllo di formazione e l'evitamento rimangono attivi. Se una perturbazione porta nuovamente il baricentro fuori dalla regione di arrivo, il comando verso il goal riprende.

> Il controllo di formazione è distribuito sul grafo. Il controllo di navigazione, nell'implementazione corrente, usa invece il baricentro calcolato dallo stato globale; non è implementato un estimatore distribuito del baricentro.

### 5.4 Potenziale repulsivo degli ostacoli

La distanza fra i bordi è detta *clearance*:

$$
\rho_{ij}=\lVert p_i-q_j\rVert-r_i-R_j.
$$

Per $\rho_{ij}\gt 0$, il potenziale ideale è:

$$
V_{o,ij}=
\begin{cases}
\dfrac{k_o}{2}\left(\dfrac{1}{\rho_{ij}}-\dfrac{1}{\rho_0}\right)^2,
&0\lt\rho_{ij}\lt\rho_0,\\
0,&\rho_{ij}\geq\rho_0.
\end{cases}
$$

Il potenziale repulsivo totale somma tutte le coppie agente–ostacolo:

$$
V_o(p,q)=\sum_{i=1}^{N}\sum_{j=1}^{M}V_{o,ij}.
$$

Indicando con $\mathcal O_i=\{j:0\lt\rho_{ij}\lt\rho_0\}$ gli ostacoli influenti, il comando nel dominio non regolarizzato è:

$$
u_{o,i}=-\nabla_{p_i}V_o
=\sum_{j\in\mathcal O_i}k_o
\left(\frac{1}{\rho_{ij}}-\frac{1}{\rho_0}\right)
\frac{p_i-q_j}{\rho_{ij}^2\lVert p_i-q_j\rVert}.
$$

Il codice utilizza una clearance regolarizzata:

$$
\widetilde\rho_{ij}=\max(\rho_{ij},\rho_{\min}).
$$

Questa sostituzione mantiene finiti potenziale e comando vicino alla singolarità, anche in caso di compenetrazione. **Nella regione regolarizzata il campo applicato non coincide con il gradiente del potenziale troncato mostrato nei grafici.** La regolarizzazione non costituisce una garanzia di non collisione. In caso di coincidenza esatta dei centri il codice assegna una direzione repulsiva convenzionale.

Nei test con ostacoli:

$$
\rho_0=2.0\,\mathrm{m}, \qquad
r_i=0.15\,\mathrm{m}, \qquad
R_j=0.45\,\mathrm{m}.
$$

Pertanto il campo si attiva per distanze fra centri inferiori a:

$$
\lVert p_i-q_j\rVert\lt r_i+R_j+\rho_0=2.6\,\mathrm{m}.
$$

#### Estensione predittiva per ostacoli mobili

Quando l'ostacolo $j$ si muove con velocità nota $v_j$, `PredictiveObstacleAvoidanceController` discretizza l'orizzonte di predizione $T_p\geq 0$ in $M_p$ passi futuri oltre all'istante corrente ($\tau_0=0$):

$$
\tau_m=\frac{m}{M_p}T_p, \qquad
\widehat q_{j,m}(t)=q_j(t)+\tau_m v_j, \qquad
m=0,1,\ldots,M_p.
$$

Per ogni coppia agente–ostacolo $(i,j)$ si considerano la distanza attuale ($m=0$) e quelle future ($m=1,\ldots,M_p$), selezionando l'istante che realizza la **distanza minore**:

$$
m_{ij}^\star=\arg\min_{m\in\{0,\ldots,M_p\}}\lVert p_i-\widehat q_{j,m}(t)\rVert,
\qquad
q_{ij}^\star=\widehat q_{j,m_{ij}^\star}(t),
$$

$$
\rho_{ij}^\star=\lVert p_i-q_{ij}^\star\rVert-r_i-R_j,
\qquad
\widetilde\rho_{ij}^\star=\max(\rho_{ij}^\star,\rho_{\min}).
$$

Il potenziale repulsivo $V_{o,ij}$ e il contributo di controllo $u_{o,i}$ sono quindi calcolati sostituendo $q_j$ con $q_{ij}^\star$ e $\rho_{ij}$ con $\rho_{ij}^\star$:

$$
u_{o,i}=\sum_{j:\,\rho_{ij}^\star\lt\rho_0}k_o
\left(\frac{1}{\widetilde\rho_{ij}^\star}-\frac{1}{\rho_0}\right)
\frac{p_i-q_{ij}^\star}{(\widetilde\rho_{ij}^\star)^2\lVert p_i-q_{ij}^\star\rVert}.
$$

Se un campione futuro ($m_{ij}^\star\gt0$) è più vicino di quello attuale, può anticipare la repulsione; se l'ostacolo si allontana dalla posizione corrente dell'agente, la distanza minima resta quella istantanea ($m_{ij}^\star=0$). Per $v_j=0$ oppure $T_p=0$ il controllore coincide con `PositionBasedObstacleAvoidanceController`.

La predizione mantiene **fissa la posizione attuale dell'agente**: non predice il suo moto e non usa velocità relative o un tempo continuo di massimo avvicinamento. Le previsioni sono ricalcolate a ogni timestep. Il minimo è campionato, quindi può non rilevare il punto più vicino fra due campioni futuri. Quando più campioni hanno uguale distanza minima, viene selezionato il primo nell'ordine temporale: il potenziale può non essere differenziabile e il controllo può cambiare bruscamente. Fuori dai pareggi e dalla regione regolarizzata, il comando coincide con l'antigradiente del ramo selezionato.

### 5.5 Composizione e significato dei potenziali

$$
u_i=u_{f,i}+u_{o,i}+\sigma\,u_{g,i},
\qquad \sigma\in\{0,1\}.
$$

Negli scenari con navigazione **baricentrica**, il supervisore mantiene $\sigma=0$ fino al raggiungimento della formazione e successivamente imposta $\sigma=1$; il controllore del goal applica inoltre la tolleranza di arrivo. Nei test senza goal, $u_{g,i}$ è assente. L'evitamento è attivo anche durante la formazione iniziale. La composizione distinta per leader e follower è descritta nella [sezione 6](#navigazione-con-nodo-leader).

Nelle regioni non regolarizzate, con ostacoli statici, navigazione attiva fuori dalla regione di arrivo e senza saturazione, la legge è coerente con la discesa del potenziale $V_f+V_g+V_o$. Per ostacoli mobili, $V_o$ dipende esplicitamente dal tempo attraverso $q_j(t)$: **non è attesa una diminuzione monotona di ogni potenziale**, né del totale, durante una perturbazione esterna.

## 6. Scenari e parametri

| Esperimento | Condizione iniziale | Goal | Ostacoli |
|---|---|---|---|
| `formation` | Agenti in posizioni casuali | Assente | Assenti |
| `formation-goal` | Agenti in posizioni casuali | Casuale, attivato dopo la formazione | Assenti |
| `leader-follower` | Poligono regolare a orientamento casuale, perturbato con `--form-up` | Solo per il leader 0; con `--form-up` si attiva dopo la formazione | Fissi e mobili (previsione a orizzonte finito) |
| `static-obstacles` | Agenti in posizioni casuali | Casuale, attivato dopo la formazione | Da 1 a 5 dischi fissi |
| `moving-obstacles` | Poligono regolare già in equilibrio | Assente | Da 1 a 3 dischi a velocità costante casuale |
| `dynamic-navigation` | Agenti in posizioni casuali | Casuale, attivato dopo la formazione | Da 1 a 3 dischi mobili su rette casuali |

Negli scenari con agenti inizialmente casuali, per $3\leq N\leq5$ le condizioni iniziali sono estratte in `[-3, 3]²`; per $N\geq6$ il semilato dello spazio di estrazione diventa $3\sqrt{N/3}$. Si rifiutano configurazioni con separazione minima inferiore a 0.5 m o area doppia dei primi tre punti inferiore a 0.2 m². Per $N\gt3$ i punti accettati sono assegnati agli identificativi ordinandoli angolarmente attorno al baricentro; questo facilita l'organizzazione ciclica iniziale senza imporre la formazione finale. Gli ostacoli mobili sono generati in modo da attraversare la zona della formazione o il corridoio previsto di navigazione: la distribuzione non è uniforme su tutto il piano e non garantisce un incontro per qualsiasi evoluzione del MAS. Non sono previsti rimbalzi ai bordi negli esperimenti correnti.

### Navigazione con nodo leader

A differenza di `formation-goal`, nello scenario `leader-follower` **solo l'agente 0 conosce il goal** e calcola il proprio comando di navigazione. Una volta iniziata la navigazione, il leader non applica correzioni di formazione. Ciascun follower calcola il proprio comando di formazione dalle posizioni dei vicini di $K_N$: non conosce il goal e non riceve né il comando del leader né quello del baricentro. Il simulatore raccoglie le osservazioni e integra i movimenti in modo sincrono, ma non c'è un supervisore di missione. Il grafo completo implica che ogni follower osserva gli altri $N-1$ agenti.

Ogni agente, incluso il leader, aggiunge al proprio comando una **repulsione calcolata localmente** dalle posizioni e velocità note degli ostacoli. Per quelli mobili seleziona il campione futuro più vicino alla propria posizione; per quelli fissi la posizione predetta coincide con quella attuale. Il default è un ostacolo fisso e uno mobile.

#### Come si raggiunge la formazione con `--form-up`

1. **Partenza perturbata.** Si parte vicino alla forma desiderata: ogni vertice del poligono regolare di riferimento è spostato casualmente. I vertici di riferimento servono solo a inizializzare l'esperimento: non sono punti che gli agenti devono inseguire.
2. **Correzione locale delle distanze.** Tutti gli agenti, incluso il leader, applicano $u_i=u_{f,i}+u_{o,i}$. Il termine $u_{f,i}$ è lo stesso [controllo a distanze della sezione 5.2](#52-potenziale-e-controllo-distribuito-di-formazione): ogni arco genera un contributo attrattivo se la distanza supera $d_{ij}$, repulsivo se è inferiore. L'agente somma le correzioni dei suoi archi e la repulsione dagli ostacoli. Non usa né il baricentro né un orientamento assoluto.
3. **Conferma e partenza.** A ogni passo ogni follower invia un bit al leader: è pronto se, per tutti i propri vicini, $\bigl|\lVert p_i-p_j\rVert-d_{ij}\bigr|\leq 0.01\,\mathrm{m}$. Il leader controlla anche i propri archi e attiva la navigazione quando tutte le conferme si riferiscono allo **stesso passo**. Non ricostruisce le distanze fra follower; aggrega i loro esiti. La simulazione assume osservazioni e messaggi sincroni, senza ritardi.
4. **Navigazione.** Il leader passa a $u_0=u_{g,0}+u_{o,0}$ e i follower continuano con $u_i=u_{f,i}+u_{o,i}$. La navigazione resta abilitata anche se la formazione si deforma durante il tragitto. Entro 10 cm dal goal si azzera solo il termine $u_{g,0}$: la repulsione rimane attiva.

Senza `--form-up`, gli agenti partono già in formazione e il leader naviga da subito. Con `--form-up`, la repulsione resta attiva anche prima della partenza: il raggiungimento della tolleranza entro la durata assegnata non è garantito. Vedi i [comandi e i risultati delle due modalità](#navigazione-leader-follower-con-ostacoli-misti). Per isolare la formazione e la navigazione dagli ostacoli, usa `--obstacle-count 0 --moving-obstacle-count 0`; per rendere l'evitamento puramente reattivo, usa `--prediction-horizon 0`.

### Interfaccia a riga di comando

| Opzione | Significato | Default di `main.py` |
|---|---|---|
| `--experiment` | Scenario da eseguire | `static-obstacles` |
| `--agent-count` | Numero di agenti del poligono regolare ($N\geq 3$) | `3` |
| `--dt` | Passo temporale in secondi | `0.01` |
| `--duration` | Durata in secondi | `25.0` |
| `--goal-distance` | Distanza iniziale del goal dal baricentro (dal leader in `leader-follower`), in metri | `8.0` |
| `--obstacle-count` | Ostacoli statici, da 1 a 5 (anche 0 in `leader-follower`) | `3` per `static-obstacles`, `1` per `leader-follower` |
| `--moving-obstacle-count` | Ostacoli mobili, da 1 a 3 (anche 0 in `leader-follower`) | `1` |
| `--prediction-horizon` | Orizzonte di predizione ostacoli mobili in secondi (`0` per reattivo) | `1.5` |
| `--prediction-steps` | Numero di campioni futuri nell'orizzonte di predizione | `10` |
| `--form-up` | Solo in `leader-follower`: parte fuori formazione e attende le conferme locali | Disabilitato |
| `--seed` | Seed delle estrazioni casuali | Nessuno |
| `--save PATH` | Salva le due figure statiche | Nessuno |
| `--export-html PATH` | Esporta pagina autonoma con slider e riproduzione | Nessuno |
| `--no-plot` | Non apre le figure statiche | Disabilitato |
| `--interactive` | Mostra lo slider locale al posto dei grafici statici | Disabilitato |

`--save outputs/test.png` produce `outputs/test_trajectories.png` e `outputs/test_potentials.png`. Il salvataggio statico non viene eseguito con `--no-plot` o `--interactive`; `--export-html` è indipendente da entrambe le opzioni. Se presenti insieme, `--interactive` ha precedenza su `--no-plot` per la visualizzazione locale.

L'assenza di `--seed` produce scenari diversi ad ogni esecuzione. I valori CLI possono differire dai default delle funzioni richiamate direttamente dall'API Python: per confronti sperimentali è opportuno specificare esplicitamente tutti i parametri.

### Parametri dei controllori negli esperimenti

| Parametro | Valore |
|---|---|
| Lato perimetrale del poligono desiderato | 2 m |
| Guadagno di formazione `gain` | $k_f(N)=\frac{3}{N}\left(\frac{\sin(\pi/N)}{\sin(\pi/3)}\right)^2$; 1.0 per $N=3$ |
| Modulo del comando di navigazione nel ramo lineare Huber | $\delta_g/N$ per agente (baricentro); $\delta_g$ per il leader |
| Soglia Huber del goal $\delta_g$ | 0.05 m |
| Tolleranza sulle distanze per avviare la navigazione baricentrica | 0.001 m |
| Tolleranza sulle distanze con `leader-follower --form-up` | 0.01 m |
| Tolleranza di arrivo $\varepsilon_g$ (baricentro o leader) | 0.1 m |
| Guadagno repulsivo negli scenari con ostacoli | 0.3 |
| Distanza di influenza misurata fra i bordi | 2.0 m |
| Clearance minima di regolarizzazione | 0.05 m |
| Orizzonte di predizione ostacoli mobili $T_p$ | 1.5 s |
| Passi futuri di predizione $M_p$ | 10 |

La scalatura del guadagno compensa la crescita del numero di archi e delle diagonali; è un accorgimento numerico, **non una garanzia di stabilità** per qualsiasi $N$ e passo. Il costo del grafo completo cresce quadraticamente nel numero di agenti e può essere necessario ridurre `--dt` per formazioni grandi.

```bash
# Quadrato con navigazione e ostacoli mobili
.venv/bin/python main.py --experiment dynamic-navigation --agent-count 4 \
  --moving-obstacle-count 2 --seed 42 --duration 30 --interactive

# Pentagono, sola formazione
.venv/bin/python main.py --experiment formation --agent-count 5 --seed 42 --interactive

# Esagono con navigazione senza ostacoli, goal vicino per osservare l'arrivo
.venv/bin/python main.py --experiment formation-goal --agent-count 6 --seed 42 \
  --goal-distance 1 --duration 140 --dt 0.05 --interactive
```

Questi parametri sono definiti nelle funzioni in `experiments/basic_formation.py`; non sono tutti esposti tramite CLI. Variando il numero di ostacoli o la distanza del goal si possono generare scenari sfavorevoli: non è garantito che la formazione iniziale venga raggiunta entro la durata assegnata. In tal caso gli esperimenti con navigazione baricentrica segnalano un errore; `leader-follower --form-up` invece conserva la traiettoria e segnala che la navigazione non è stata attivata.

## 7. Architettura e dati registrati

```text
.
├── README.md
├── main.py
├── pyproject.toml
├── docs/
│   ├── results/                 # Figure riproducibili incluse nel README
│   └── interactive/             # Esportazioni HTML autonome
├── src/mas_formation/
│   ├── models/
│   │   ├── agent.py             # Dinamica e saturazione
│   │   ├── obstacle.py          # Disco statico o a velocità costante
│   │   ├── environment.py       # Aggiornamento sincrono
│   │   └── formation.py         # Grafo e vincoli di distanza
│   ├── controllers/
│   │   ├── formation.py         # Gradiente del potenziale di formazione
│   │   ├── navigation.py        # Navigazione del baricentro
│   │   ├── obstacle_avoidance.py
│   │   └── mission.py           # Composizione e supervisione
│   └── experiments/
│       ├── basic_formation.py   # Scenari, raccolta dati, grafici Matplotlib
│       ├── leader_agents.py     # Controllo locale e conferme di formazione
│       ├── html_viewer.py       # Esportazione interattiva per browser
│       └── compare_avoidance.py # Confronto reattivo–predittivo e artefatti
├── scripts/
│   └── verify_clean_environment.py # Build, installazione isolata, test e smoke test CLI
├── tests/
└── outputs/                    # Risultati delle esecuzioni locali
```

`Environment` contiene agenti e ostacoli. Le leggi di controllo restano separate dai modelli dinamici. `FormationThenGoalController` gestisce la sequenza formazione–navigazione; `FormationWithObstacleAvoidanceController` combina formazione ed evitamento senza goal. `StaticObstacleAvoidanceController` limita gli ingressi a ostacoli immobili, `PositionBasedObstacleAvoidanceController` usa la sola posizione istantanea e `PredictiveObstacleAvoidanceController` valuta la distanza minima sull'orizzonte futuro degli ostacoli mobili.

Le funzioni di esperimento restituiscono strutture dati con:

- `times`: vettore degli istanti registrati;
- `positions`: array con forma `(timestep, agente, coordinata)`;
- `potentials`: valori del potenziale di formazione;
- `goal`, `navigation_start_time`, `goal_potentials`: per gli scenari di navigazione;
- `leader_id`: identificativo del leader nello scenario `leader-follower`; `navigation_start_time` è `None` se il leader non ha iniziato a navigare;
- `obstacle_positions`: storia dei centri negli scenari dinamici;
- `obstacle_potentials`: repulsione totale negli scenari con ostacoli.

Prima dell'attivazione del goal, il relativo potenziale è rappresentato da `NaN` nei dati Python e da `null` nell'esportazione HTML. Le posizioni storiche degli ostacoli sono disponibili nell'array dedicato: gli oggetti `DynamicObstacle` contenuti nel risultato mantengono invece lo stato finale.

## 8. Verifica e interpretazione dei risultati

### Test automatici

```bash
.venv/bin/python -m pytest -q
```

I test della Huber verificano il valore non scalato del potenziale, la corrispondenza tra comando e antigradiente (baricentro e leader, in entrambi i rami) e l'effetto della tolleranza di arrivo. La [verifica in ambiente isolato](docs/VERIFICA_FINALE.md) documenta anche i collaudi della versione precedente. Il superamento dei test non equivale a una certificazione di sicurezza.

### Indicatori quantitativi

L'errore su un arco e la distanza dal goal sono:

$$
e_{ij}(t)=\lVert p_i(t)-p_j(t)\rVert-d_{ij},
\qquad e_g(t)=\lVert c(t)-g\rVert.
$$

`main.py` stampa potenziale di formazione iniziale e finale, errori finali sugli archi e, quando presente, distanza del baricentro dal goal e istante di avvio della navigazione. Negli scenari con navigazione baricentrica è il **baricentro**, non ogni singolo agente, a dover raggiungere il goal. In `leader-follower` la distanza riportata è invece quella del **leader**.

Per analizzare la sicurezza si può valutare:

$$
\rho_{\mathrm{min,obs}}=\min_{k,i,j}
\left(\lVert p_i[k]-q_j[k]\rVert-r_i-R_j\right).
$$

Una clearance campionata positiva non esclude collisioni fra campioni temporali. È inoltre necessario distinguere un equilibrio reale da un moto lento: un plateau dei potenziali suggerisce un arresto, ma occorre verificare anche la norma del comando totale e la risposta a perturbazioni.

### Lettura dei grafici

- L'asse verticale dei potenziali è **logaritmico**: gli zeri non vengono disegnati.
- Valori di formazione dell'ordine di `1e-30` rappresentano precisione numerica, non una deformazione fisicamente significativa.
- I potenziali hanno scale e guadagni differenti: il confronto diretto delle loro altezze non misura da solo l'importanza dei rispettivi comandi.
- Un incrocio di traiettorie non prova una collisione: le entità devono occupare la stessa regione allo **stesso istante**. Lo slider è utile per verificarne la sequenza temporale.
- Il mantenimento della forma è un obiettivo del controllo, non un vincolo geometrico rigido imposto durante l'integrazione: deformazioni transitorie o residue sono possibili.

## 9. Limiti e sviluppi futuri

L'implementazione è destinata allo studio didattico e sperimentale. Non include:

1. garanzie formali di collision avoidance o convergenza globale;
2. eliminazione dei minimi locali degli APF;
3. un controllo dedicato alle collisioni fra agenti della formazione;
4. interazioni o collision avoidance fra ostacoli;
5. stima con rumore, ritardi di comunicazione o limiti di sensing;
6. ostacoli con velocità variabile nel tempo o traiettorie curvilinee;
7. un vincolo di mantenimento del baricentro negli esperimenti senza goal;
8. una previsione del moto degli agenti o una verifica continua tra campioni futuri;
9. una garanzia di regolarità del comando nei cambiamenti del campione minimo.

Questi limiti vanno riportati anche nella relazione: l'evitamento predittivo anticipa alcuni incontri ma non risolve la non completezza degli APF.

Possibili sviluppi futuri riguardano l'inclusione della velocità nominale dell'agente nella stima del punto di massimo avvicinamento e l'estensione a ostacoli con moto non rettilineo uniforme.
