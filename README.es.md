<p align="center">
  <img src="assets/banner.jpg" alt="An amber wax seal on an ink-blue contract, with a row of steps and exactly one step checked" width="100%">
  <br><img src="assets/banner.svg" alt="Oath: respuestas de IA rápidas en Radix, juradas con una fianza. Confía, pero verifica un paso." width="100%">
</p>

<p align="center">
  <img alt="Licencia: Apache-2.0" src="https://img.shields.io/badge/licencia-Apache--2.0-151821?style=flat-square">
  <img alt="Red: Stokenet" src="https://img.shields.io/badge/red-Stokenet-E9A426?style=flat-square">
  <img alt="Scrypto 1.4.0" src="https://img.shields.io/badge/Scrypto-1.4.0-151821?style=flat-square">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/Rust-1.92-151821?style=flat-square">
  <img alt="Modelo: TinyDecide 10,4 M" src="https://img.shields.io/badge/modelo-TinyDecide%2010%2C4%20M-E9A426?style=flat-square">
  <img alt="Estado: prototipo de investigación" src="https://img.shields.io/badge/estado-prototipo%20de%20investigaci%C3%B3n-8C8F9C?style=flat-square">
</p>

<p align="center"><a href="README.md">Read in English</a></p>

# Oath

**Respuestas de IA rápidas en Radix, juradas con una fianza.**

Oath es un nodo de inferencia optimista para Radix. Un contrato hace una pregunta sobre un texto; un nodo Oath responde
en segundos y deja una fianza que respalda la respuesta. Cualquiera puede impugnarla, y entonces la cadena vuelve a
calcular **un solo paso** del modelo para zanjar la disputa. Si el nodo mintió, pierde la fianza y su depósito.

El modelo es [TinyDecide](https://huggingface.co/TheREZOR/TinyDecide) (10,4 M de parámetros, Apache-2.0), ejecutado
con aritmética entera para que el nodo y el contrato calculen los mismos bits. El contrato es `DecisionEngine` v0.5,
desplegado en Stokenet.

> *Confía, pero verifica un paso.*


> **En mainnet de Radix.** Un clasificador de sentimiento se ejecuta *dentro* de un contrato inteligente en mainnet de
> Radix, en una transacción (~0,35 XRD), con el mismo enfoque entero que este motor. Pruébalo con tu Radix Wallet:
> **[ia.aprendescrypto.com](https://ia.aprendescrypto.com)** · el artículo (ES/EN) está enlazado allí.

## Por qué

Ejecutar un modelo dentro de un contrato es posible: `DecisionEngine` lo hace con un *crank*, un paso del modelo por
transacción. Pero un crank completo cuesta lo que cuesta:

| | Crank (la cadena lo calcula todo) | Oath (optimista) |
|---|---|---|
| Tiempo hasta la respuesta | de 2 a 11 minutos | **2-3 segundos** tras la petición |
| Coste de red por petición | de 35 a 435 XRD | **2-4 XRD** (petición, respuesta y cobro) |
| Transacciones | de 26 a 134 | 3 |
| Quién calcula | la cadena, todos los pasos | un nodo, fuera de la cadena; la cadena solo si hay impugnación |

Oath conserva la garantía y se ahorra la factura. La cadena sigue siendo el árbitro, pero solo trabaja cuando alguien
impugna una respuesta, y solo en el paso en disputa.

## Para qué

Para contratos que necesitan una **decisión de IA que puedan verificar**, no un oráculo en el que tengan que creer:

- clasificar o etiquetar un mensaje (`choice`: de 2 a 32 opciones);
- un juicio de sí o no con su probabilidad (`noul`: «este mensaje es negativo»);
- una puntuación en una escala ordenada (`score`: «¿cuán urgente es?»);
- extraer un fragmento (`span`: «la hora o la fecha»).

Cada petición lleva un mensaje (hasta 127 tokens, en inglés) y una pregunta. La respuesta es firme cuando se cierra la
ventana de impugnación, y `result` solo devuelve respuestas firmes.

Oath hace que una respuesta sea **verificable**, no **sabia**. TinyDecide es un modelo pequeño: en algunas preguntas
empata con una regla de palabras clave, y quien tenga los pesos públicos puede buscar entradas que lo engañen. Úsalo
donde una respuesta equivocada tenga un daño acotado, y elige una fianza a la altura de lo que está en juego.

## Cómo funciona

```mermaid
sequenceDiagram
    autonumber
    participant R as Quien pide
    participant C as DecisionEngine (Stokenet)
    participant N as Nodo Oath (asignado)
    participant M as Otro nodo Oath
    participant W as Vigilante (cualquiera)

    Note over N,M: register(nombre, depósito de 500 XRD): abierto a todos,<br/>insignia intransferible, entra en la lista activa
    R->>C: request_fast(mensaje, pregunta, fianza ≥ 100 XRD) + tarifa de 5 XRD
    C-->>N: RequestCreated: asignado = active[id mod n]
    Note over N: calcula la traza completa fuera de la cadena<br/>(el mismo motor entero que el contrato)
    N->>C: respond(respuesta, hash de cada estado intermedio) + fianza
    Note over C: guarda Blake2b(traza) y bloquea la fianza
    alt el nodo asignado calla 20 s
        M->>C: respond(...) (relevo: responde cualquier nodo activo)
    end
    C-->>W: ResponseSubmitted (respuesta + hashes)
    W->>W: recalcula la traza y compara hash a hash
    alt todos los hashes coinciden
        Note over C: se cierra la ventana de impugnación (300 s)
        N->>C: finalize: tarifa + fianza para el nodo
        R->>C: result(id): la respuesta, ya firme
    else primer hash falso en el paso k
        W->>C: challenge(id, k, hashes, estado anterior a k)
        Note over C: comprueba el estado contra el hash k−1,<br/>recalcula solo el paso k y obtiene otro hash
        C->>W: media fianza
        Note over C: todo el depósito del nodo queda bloqueado en `slashed`,<br/>y el nodo sale de la lista activa
        R->>C: refund(ticket): la otra media fianza + la tarifa de 5 XRD
    end
    opt nadie responde en 600 s
        R->>C: refund: se devuelve la tarifa
    end
```

**Registro abierto.** Cualquiera puede tener un nodo bloqueando `min_stake` (500 XRD en el despliegue v0.5). La
insignia del nodo no puede salir de su cuenta: no se compra, no se vende y no se mueve.

**Turnos y relevo.** Las peticiones se reparten por turnos (`id mod n` sobre los nodos activos, en orden de registro).
El nodo asignado responde en exclusiva durante 20 s; después, puede responder cualquier nodo activo. Sin carreras, sin
transacciones perdidas, y un nodo caído no bloquea ninguna petición.

**Basta un paso.** El nodo se compromete con el hash del estado tras cada paso (embedding, cada pieza de las 24 medias
capas y respuesta). Si la respuesta es falsa, hay un primer hash falso; el estado anterior es correcto y cualquiera
puede calcularlo. El contrato recalcula ese único paso (el mayor cabe en una transacción: 85,7 M de los 100 M de
unidades de ejecución) y la mentira queda probada. Si todos los hashes son correctos, ninguna impugnación puede ganar:
el motor es determinista y la codificación del estado es canónica.

**Lo que cuesta mentir.** Todo el depósito (al menos 500 XRD) más media fianza. Un nodo que se impugna a sí mismo
pierde igualmente el depósito.

**Antes de servir, el nodo se comprueba a sí mismo.** `oath serve` y `oath watch` no arrancan si no se cumple:

1. el `model_id` del componente es el hash de los pesos locales (`a16fd5ab…` en la v0.5);
2. esta compilación reproduce la traza dorada bit a bit (56 peticiones, T de 2 a 320, todos los tipos de pregunta;
   `node/golden`);
3. el código del paquete desplegado tiene el hash que figura en `node/code-identity.json` (`91783df8…caae` en la v0.5).

## Resultados

Medidos en Stokenet en diciembre de 2026, con las cifras tal como se registraron.

**Respuestas honestas** (v0.4, un nodo):

| Longitud (T) | Pasos del crank | Respuesta tras la petición | Traza nativa | Red: petición + respuesta + cobro | Crank |
|---|---|---|---|---|---|
| 25-41 | 26 | **2,3-2,8 s** sola; 5-9 s en cola | 45-67 ms | 2,2 XRD | 35-90 XRD, ~2 min |
| 127 | 50 | 9 s (en cola) | 221 ms | 2,5 XRD | ~150 XRD, ~4 min |
| 151-152 | 62 | 9-12 s (en cola) | 263-271 ms | 2,7 XRD | 166-185 XRD, ~5 min |
| 318 | 134 | 13-17 s (en cola) | 640-680 ms | 3,5 XRD | 414-435 XRD, ~11 min |

Quien pide paga además los 5 XRD de tarifa al nodo (es un pago al nodo, no un coste de red).

**Mentiras.** Se ordenó al nodo mentir en seis tipos de paso distintos. El vigilante impugnó **las seis con éxito**,
entre 6 y 16 s después de cada mentira:

| T | Paso falso | Impugnación: ejecución | Tamaño tx | Coste | Recompensa | Vuelve a quien pidió |
|---|---|---|---|---|---|---|
| 26 | 0 (embedding) | 19,1 M | 1,2 KB | 1,1 XRD | 50 | 55 |
| 127 | 25 | 38,1 M | 67 KB | 8,4 XRD | 50 | 55 |
| 152 | 61 (respuesta) | 15,0 M | 80 KB | 8,5 XRD | 52 | 57 |
| 318 | 3 (consultas, con K/V) | 68,9 M | **412 KB** | 42,8 XRD | 98 | 103 |
| 318 | 1 (K/V) | 52,3 M | 168 KB | 18,7 XRD | 98 | 103 |
| 318 | 132 (último estado) | 62,0 M | 168 KB | 19,2 XRD | 98 | 103 |

Impugnar pasos verdaderos, alterar el estado de entrada, responder sin insignia o pedir el reembolso antes de tiempo
fallaron en la cadena con el motivo esperado.

**Dos nodos y registro abierto** (v0.5, nodos en dos máquinas y cuentas distintas, un vigilante):

| Prueba | Resultado |
|---|---|
| 8 peticiones seguidas | 4 a cada nodo por turno, respondidas en 2,5-4,5 s, **ninguna transacción fallida**; todas verificadas y cobradas |
| Relevo (un nodo parado) | su petición la respondió el otro nodo 25 s después de crearse (20 s de exclusiva + 5 s) |
| Mentira en el paso 13 | impugnada 4 s después de la respuesta (29,6 M, 3,6 XRD); 500 XRD de depósito bloqueados para siempre; el nodo salió del turno |
| Baja | `withdraw_stake` antes de la ventana: rechazado; después, 500 XRD de vuelta |

**Sobre nuestro propio gateway.** El mismo nodo y el mismo vigilante funcionaron contra **Periscope**, un gateway
ligero propio sobre un nodo completo de Stokenet, en lugar del Gateway público: tres peticiones respondidas y
verificadas (4,8, 7,8 y 9,2 s desde la petición confirmada hasta la respuesta confirmada, enviadas seguidas), y el
informe de la cadena idéntico al del Gateway público en 14 de 14 peticiones.

## Arranque rápido

Requisitos: Linux o macOS, Rust 1.92.0 con `wasm32-unknown-unknown` (lo toma de `rust-toolchain.toml`), Python 3 con
`numpy` y `curl`. En macOS el blueprint necesita un `clang` con destino wasm32 (LLVM de Homebrew:
`export CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang`).

```bash
# 1. Pesos: descarga TinyDecide en un commit fijo, comprueba el SHA-256, exporta los blobs enteros y los comprueba
tools/fetch-model.sh

# 2. Compila el nodo
cd node && cargo build --release && cd ..
alias oath="$PWD/node/target/release/oath"

# 3. Comprobaciones sin red
oath model-id          # a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c
oath golden-check      # 56 peticiones, todos los hashes iguales a la traza dorada
oath trace examples/requests_fast.json   # hashes de estado y respuestas, en nativo

# 4. Comprobaciones de solo lectura contra Stokenet (sin transacciones)
oath identity          # model_id, traza dorada y hash del código del paquete desplegado
oath report            # todas las peticiones rápidas del despliegue v0.5, leídas de la cadena
```

Órdenes que **envían transacciones** (solo XRD de prueba de Stokenet; las claves viven en `~/.oath/`, con permisos
600, y nunca se imprimen):

```bash
cd tools/stokenet && cargo build --release && cd ../..
STOKENET_KEY=crank tools/stokenet/target/release/stokenet keygen    # clave de un nodo
STOKENET_KEY=crank tools/stokenet/target/release/stokenet faucet    # XRD de prueba

NODE_KEY=crank  oath register mi-nodo     # bloquea 500 XRD y recibe la insignia de nodo
NODE_KEY=crank  oath serve                # responde lo asignado y cobra tras la ventana
WATCH_KEY=crank2 oath watch               # verifica cada respuesta e impugna el primer paso falso
oath request examples/requests_fast.json  # pregunta (clave «main»; BOND=... para elegir la fianza)
```

`GATEWAY=<url>` apunta el nodo a otro gateway. Un vigilante no debería leer de la misma fuente que el nodo al que
vigila. `DEPLOY_STATE=<fichero>` elige otro despliegue (`oath deploy` publica uno nuevo desde
`blueprints/decision-engine`).

## Modelo de seguridad

Lo que Oath garantiza: una respuesta firme es la que da el modelo con esa entrada, o alguien cobró por demostrar que
no lo es.

En qué se apoya:

- **Al menos un vigilante honesto en línea durante la ventana** (300 s en la v0.5). Vigilar está abierto a todos;
  nada impide vigilar tus propias peticiones.
- **La fianza cubre lo que está en juego.** La elige quien pide (al menos `min_bond`). Impugnar cuesta sobre todo por
  el tamaño de la transacción (unos 0,1 XRD por KB; el mayor estado ronda los 410 KB, unos 43 XRD), así que
  `oath request` propone por defecto 4 veces la peor impugnación para esa longitud.
- **Una fuente de datos de la cadena en la que el vigilante confíe.** Radix no tiene cliente ligero y el Gateway no
  sirve pruebas de inclusión. Usa tu propio gateway (como con Periscope) o contrasta varios.
- **Determinismo.** El nodo y el contrato ejecutan el mismo motor entero (Exacto), y el nodo comprueba el hash del
  código desplegado y la traza dorada antes de arrancar.

Costes y bordes conocidos:

- Una impugnación paga su transacción aunque otra impugnación gane la carrera. Con un vigilante por petición no ocurre.
- Solo responden quienes tienen insignia, así que nadie puede copiar la respuesta de un nodo del mempool y cobrar su
  tarifa.
- Un nodo que responde basura solo retrasa la petición: pierde el depósito, y quien pidió recupera la tarifa y media
  fianza y puede volver a preguntar.
- Integridad no es calidad: los pesos son públicos y se pueden buscar fuera de la cadena entradas que engañen al modelo.

## Límites

- Solo Stokenet. Mainnet queda fuera de alcance por ahora.
- Probado a pequeña escala: dos nodos y un vigilante, del mismo equipo.
- Solo inglés; hasta 127 tokens de mensaje más la pregunta (T ≤ 320 en total).
- Los parámetros de la v0.5 (`node_fee` 5, `min_bond` 100, `min_stake` 500 XRD, turno de 20 s, ventana de 300 s,
  600 s para responder) quedan fijos al sellar el modelo; un despliegue nuevo puede elegir otros.

## Repositorio

| Ruta | Qué hay |
|---|---|
| `node/` | el nodo y el vigilante (binario `oath`), la traza dorada y los hashes de código esperados |
| `blueprints/decision-engine/` | el blueprint `DecisionEngine` v0.5 (crank + modo optimista + registro abierto) y sus pruebas en el simulador |
| `tools/stokenet/` | cliente mínimo de Stokenet: claves, faucet, manifiestos, envío, Gateway |
| `tools/repro-build/` | compilación reproducible y hash del código del blueprint |
| `tools/fetch-model.sh`, `tools/export_int.py` | pesos: descarga, comprobación y exportación a blobs enteros |
| `deployments/` | direcciones públicas del despliegue v0.5 |
| `examples/` | peticiones de ejemplo (también las peticiones reales de la traza dorada) |
| `vendor/exacto/` | copia fijada de Exacto, el motor entero (crate `tinydecide-int`) |
| `vendor/tinydecide/` | el runtime oficial de TinyDecide en Rust, por su tokenizador |
| `docs/` | referencia del protocolo y compilación reproducible |

Direcciones públicas del despliegue v0.5 en Stokenet:

- componente `component_tdx_2_1cpfmgc3jpmqemunr0vtrsvzzfmksx727c2sjje3trsxuvfcur20u5y`
- paquete `package_tdx_2_1ph09ngjsm4purxm0jh87eyhaupyqf9kk7m5794k6xa7y8wyvhlzngj` (hash del código `91783df8…caae`)

## Compilar y probar

```bash
(cd node && cargo test --release)                         # el nodo, con la traza dorada si están los pesos
(cd blueprints/decision-engine && cargo test --release)   # el blueprint en el simulador del Radix Engine
(cd vendor/exacto && cargo test --release)                # el motor entero
tools/repro-build/build.sh portable                       # hash del código, independiente de la ruta
```

El paquete desplegado se puede recompilar bit a bit; [docs/reproducible-build.md](docs/reproducible-build.md) explica
cómo, y por qué el hash desplegado depende de las rutas de la máquina donde se compiló.

## Hoja de ruta

- **DecisionEngine v0.6** (en curso, fuera de este repositorio): un tope de exposición por nodo, una fianza que crece
  con la longitud de la petición, una recompensa para quien impugna pagada con los depósitos castigados, plazos por
  época y por hora, `finalize` abierto a cualquiera y un `model_id` que también liga las tablas del motor. Pasa sus
  pruebas en el simulador pero no se ha desplegado, así que Oath publica el contrato v0.5, el que se probó en la cadena.
- Compilaciones portables en cada despliegue nuevo, para que cualquiera compruebe el hash del código desde cualquier
  máquina.
- Más vigilantes, con fuentes de datos independientes.

## El nombre

Un juramento es una promesa con algo en juego. Un nodo Oath jura cada respuesta con una fianza, y la cadena le hace
cumplir su palabra, paso a paso.

## Licencia

Apache-2.0, ver [LICENSE](LICENSE). TinyDecide pertenece a sus autores y se usa bajo Apache-2.0; ver
[NOTICE](NOTICE). Los pesos no forman parte de este repositorio.
