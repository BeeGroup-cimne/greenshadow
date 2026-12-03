# Plan: catálogo de sistemas FV, pérdidas, costes, conexión a red y selección agrivoltaica con límite de pérdida de cosecha

**Estado:** revisión 5 (2026-11-11). **F0, F1, F2 y F3a hechas (2026-11-09);
F3b, F4, F4b, F5 y F6 hechas (2026-11-10); F7, F8, F9 y F9b hechas
(2026-11-11); F10 hecha (2026-11-12).** Las teselas LiDAR de F9 se descargan
desde 2026-11-17 de la nube de IRDAT y Pradamano corre de punta a punta; desde
2026-11-20 F9b descarga el LiDAR y las ortofotos del CDD de la DGT con un
cliente propio y la cuenta del usuario. La revisión 5
cierra las preguntas 3 y 4 (§12) y añade F8–F10. El manual está en
`docs/manual/`; F8 en su capítulo 11. F1 documentada en
`docs/pv_losses.md`; F2 en `docs/parcel_pv.md` §5, `docs/rooftop_pv.md` §5 y
`docs/pv_catalogue_table.md` (generada); F3a en `docs/grid_data.md`; F3b en
`docs/grid_connection.md`; F4 en `docs/crop_light.md`; F4b en `docs/parcel_sources.md`; F5 en `docs/crop_light.md` §7; F6 en `docs/parcel_pv.md` §5; F10 en `docs/pipelines.md` §5, `docs/parcel_sources.md` §6 y `docs/grid_data.md` §4d. Actualizar el *Estado* al cerrar cada fase, como en
`docs/pv_tracking_irradiance_plan.md`.

**Desviaciones respecto al plan (F0):**

* Eficiencia STC de `topcon_mono`/`topcon_bifacial`: 0.225–0.235 (central
  0.23), no 0.215–0.225. Las potencias de §2.2 la implican: 632 Wp sobre
  2.701 m² es 23.4 %, 462 Wp sobre 1762 × 1134 mm es 23.1 %. Un test
  comprueba que potencia de formato y eficiencia concuerdan (±5 %).
* El semitransparente lleva `efficiency_from_transmittance: true` en el YAML:
  solo él deriva `η_opaco × (1 − τ)`; el bifacial (τ = 0.02 entre células)
  conserva la eficiencia de ficha.
* `PyYAML` pasa a dependencia obligatoria (el catálogo es núcleo); `pvlib`
  en el extra `solar`; nuevo extra `grid` (`hypercadaster_ES`, `pyrosm`).
* Umbral `mv_max_kw` de España: 5–10 MW como rango (central 7.5 MW).

**Desviaciones respecto al plan (F2):**

* Calibración de los casos de cordura (§5.2): con los valores del plan, la
  cubierta C&I de chapa de 100 kWp salía a 0.43 €/Wp (rango 0.50–0.80), igual
  que el suelo. Se añade la partida `roof_works` (trabajo en altura:
  andamio/plataforma, líneas de vida, izado; 0.03/0.05/0.08 €/Wp) y la mano
  de obra C&I pasa a 0.10/0.15/0.20 €/Wp. Resultado central: residencial
  1.11, C&I 0.54, suelo 5 MWp 0.44, elevada herbáceos 0.99, elevada
  permanentes 0.71 €/Wp, todos en rango.
* La razón elevada herbáceos : permanentes : suelo sale 2.26 : 1.61 : 1, no
  ≈ 1.6 : 1.25 : 1. Las partidas de estructura y obra son las de las guías
  italianas, pero con los módulos de 2026 (0.12–0.13 €/Wp frente a ~0.25 en
  2022) la estructura pesa más. El test exige el orden y bandas (1.5–2.6 y
  1.2–1.9).
* Economías de escala (§5.3): el factor `(P/100 kWp)^-0.125`, acotado a
  [0.5, 2], se aplica al margen del instalador sobre el módulo, a la mano de
  obra y a la parte proporcional de los costes blandos (no al fijo).
* Inversor por tamaño: string pequeño hasta 30 kW AC, grande por encima
  (`design.inverter_small_max_kw`), en coste y, en tejados
  (`LossModel(inverter_class="auto")`), también en eficiencia.
* `MountingSystem` gana `module_tech`, `structure_cost_key`,
  `civil_cost_key`, `om_cost_key`, `inverter_class` y `fenced`; no
  `thermal_u`, `dc_ac_ratio` ni `agri_priority_tracking` (los dos primeros
  vienen del `LossModel` común; el tercero es de F5). Un sistema sin
  `structure_cost_key` se costea con su capex plano, con aviso.
  `cost_model="flat"` reproduce los costes planos de antes.
* Vallado: el perímetro del área edificable de la parcela, solo en campos FV
  y pastoreo (`fenced`). Monitorización: estación microclima (capex) e
  informe anual por ha (opex) en toda agrivoltaica.
* `Economics.degradation_per_year` pasa de 0.005 a 0.004. La reposición del
  inversor (70 % en el año 13) entra en VAN y LCOE vía
  `project_cashflows(one_off_eur=...)`. Seguro como % del capex.
  Desmantelamiento, arrendamiento, PPA y autoconsumo agrícola (§8.1) no se
  implementan aún.
* Tejados: `RooftopSystem` y `value_rooftop_scenarios` en el nuevo
  `rooftop_economics.py`; sin autoconsumo (decisión del 2026-11-09): capex
  por partida, opex y LCOE, sin VAN. El uso del edificio viene del catastro
  (hypercadaster_ES, edificio con mayor solape): residencial y servicios →
  teja, agrario e industrial → chapa; además decide módulo (full black en
  vivienda) y mano de obra. Sin uso: teja y residencial hasta 30 kWp.
* Tiendas Este-Oeste: celda = tienda de dos módulos espalda con espalda,
  cumbrera N-S alineada con el norte de la cuadrícula; el pasillo
  (0.6 m cada 4 tiendas) se reparte como hueco uniforme entre tiendas.
  Escenarios `ew_10`, `ew_15`; térmica semi-integrada.
* Módulos: `DEFAULT_MODULES` = 2382, 2278, 1762 × 1134 mm y la eficiencia por
  defecto de los planificadores pasa de 0.21 a la del catálogo (0.23).
* Resultados en Alpicat (2023, con la cadena de pérdidas): tejados `best`
  54.5 MWp / 69.3 GWh (antes 49.5 / 62.7; tabla por formato en CHANGELOG),
  0.65 €/Wp y LCOE mediano 66 €/MWh en vivienda, 53 en industrial; las
  tiendas E-O apenas entran en `best` (el criterio es energía y el módulo
  plano cabe un 20 % más). Parcelas: capex de campo fijo 0.55 → 0.44 €/Wp,
  elevada 0.95 → 0.99; el sistema ganador cambia en el 34 % de las 837
  parcelas y la agrivoltaica gana en 354 (antes 206), sobre todo entre filas
  sin vallado y pastoreo. Con `performance_ratio=0.80`, `cost_model="flat"`,
  los módulos y la eficiencia antiguos, degradación 0.005 y `ew_tilts=()`,
  tejados y parcelas idénticos a antes de F1 (test 6).

**Desviaciones respecto al plan (F1):**

* `t2m` y viento: ERA5-Land de hypercadaster_ES ya trae `airTemperature`
  (°C) y `windSpeed`; `weather.py` no cambia.
* Las longitudes de cable (§3.1, «Longitudes») no se trazan aún: la cadena
  toma el cable dimensionado justo al objetivo (DC 1.5 %, AC 1 % a potencia
  nominal) × el factor I²R anual del sitio. `cable_loss`/`size_cable` existen
  y se usarán con el BOS en F2. Objetivo AC: 1 % (la tabla de §3), no el
  1.5 % de caída máxima.
* Transformador y línea MT: por planta (edificio o escenario de parcela)
  cuando `p_ac = P_dc / (DC/AC)` supera `grid.ES.lv_max_kw` (100 kW); línea MT
  con valor constante (0.3 %) hasta que F3b dé la distancia.
* Clases de inversor: tejados `string_small` (0.975), parcelas
  `string_large` (0.983).
* Los factores de sitio se escriben uno por planificador
  (`site_loss_factors_roofs.csv`, `site_loss_factors_parcels.csv`), porque el
  recorte depende del `LossModel` de cada uno.
* `performance_ratio` pasa a `None` por defecto (cadena de pérdidas); con un
  número se usa como antes con `DeprecationWarning`.
* La degradación de 0.4 %/año (TOPCon) queda para F2, cuando `Economics` lea
  el catálogo.
* Resultados en Alpicat (2023, DISC): PR equivalente de tejados 0.81–0.84
  (mediana 0.82; coplanar residencial 0.829–0.830, en el borde alto del rango
  0.75–0.83), de parcelas 0.82–0.84 según sistema (fijo Sur 30°: 0.832);
  energía +2–5 % frente a 0.80; el mejor escenario por VAN cambia en el 4.5 %
  de las parcelas. Con `performance_ratio=0.80`, tejados y parcelas idénticos
  a la versión anterior (test 6).

**Desviaciones respecto al plan (F10):**

* **Parcelas: catastro donde existe, celdas de 100 m en el resto.** HMU no
  ha entregado parcelas ni cultivos. El WFS de la Región de Creta
  (`gis.crete.gov.gr`) republica las parcelas del Catastro Helénico (KAEK,
  mayo de 2024), pero solo donde el catastro está en funcionamiento: los
  cascos de Heraklion, Chania, Rethymno y Agios Nikolaos y Gavdos, 378 km²
  de 8.300; Tybakio no tiene ninguna. Los servicios INSPIRE del propio
  catastro (`gis.ktimanet.gr`) devuelven 404 y el SIGPAC de OPEKEPE solo se
  ve. `crete_data.crete_cadastre` las lee; `parcel_sources.grid_cells`
  cubre el resto; un fichero de HMU entra con `--parcels-file`. Una celda
  no es una explotación: su VAN es lo que ganaría una planta en esa
  hectárea.
* **Edificios: Overture, no previsto.** Las huellas de OSM y las de
  Microsoft (aprendidas de imágenes), por caja desde el bucket S3 de
  Overture con DuckDB (`crete_data.overture_buildings`). Se recortan de las
  parcelas para que los trazados guarden su retranqueo; una parcela
  construida en su mitad o más se excluye.
* **Cultivo: CORINE 2018, no previsto.** EUCROPMAP pone los olivares en su
  clase 300 con el matorral, y en Creta casi todo es olivar. CORINE (clase
  223) se lee del servicio de mapas público de la EEA y cubre donde
  EUCROPMAP no ve cultivo. OSM corrige encima donde tiene polígonos: solo
  20.500 ha de frutales en toda la isla. Un frutal de OSM sin `trees` se
  toma por olivar.
* **Invernaderos excluidos:** el catálogo no tiene sistema sobre
  invernadero (OSM `landuse=greenhouse_horticulture`, `building=greenhouse`).
* **Capas del socio:** excluyen los yacimientos arqueológicos, lagos y aguas
  de transición, a partir de la mitad de la parcela. Natura 2000, áreas
  protegidas y sus zonas, corredores, zonas inundables y hábitats solo se
  informan (`<capa>_share`): la ley griega los pondera caso a caso. El zip
  del socio se lee tal cual (zip de zips, mitad Este con épsilon griega).
* **Terreno: las curvas de nivel del socio, GLO-30 de relleno**, a 10 m.
  GLO-30 es un modelo de superficie de 2011-2015 a 30 m; los 10 m solo
  dejan que el planificador trace filas en una hectárea. Sin vegetación,
  filas de cultivo ni tejados. Margen de 5 km y radio de SVF de 1 km, por
  el horizonte de las montañas.
* **Curvas de nivel:** `dem_terrain.read_contours` y `contours_to_dem`
  (interpolación lineal sobre la triangulación de sus vértices, GLO-30
  fuera). El DWG es AutoCAD 2018, que GDAL no lee. Compilar LibreDWG desde
  su código fuente fue denegado por el clasificador de permisos, y no se
  reintentó. El 2026-11-12 el usuario propuso
  [DWG-to-DXF-Converter](https://github.com/zheimr/DWG-to-DXF-Converter),
  un envoltorio de Aspose.CAD para Python (comercial, con versión de
  evaluación gratuita). Se usa Aspose.CAD directamente, en un venv aparte
  (`helpers/dwg_contours.py`):
  - la versión de evaluación exporta un DXF escalado y desplazado para
    caber en una página (factor 25,53), y su modelo de objetos solo muestra
    las 100 primeras entidades, pero con sus coordenadas reales;
  - el script ajusta la transformación afín del DXF sobre esas 100
    polilíneas y la rechaza si no es exacta (residuo < 1 µm);
  - su runtime .NET falla en la segunda ejecución al leer la caché de
    fuentes que escribe en la primera (busca libssl 1.1): cada ejecución
    usa una caché nueva.
  Resultado, `crete_files/Crete_Isolines.gpkg`: 20.970 curvas cada 20 m
  sobre toda la isla, en EPSG:2100. Frente a GLO-30, mediana +2,6 m y el
  90 % a menos de 16 m. 82 curvas (0,4 %) se desvían más de 100 m (curvas
  interiores a 0 m, curvas de 3.000 m en el Dikti, que mide 2.148 m):
  `contours_to_dem` descarta las que se alejan más de 100 m de GLO-30. El
  pipeline usa el GeoPackage por defecto si existe (`--no-contours` para
  GLO-30 solo).
* **Área:** límites de OSM (nivel 7 municipios, 8 unidades municipales; las
  unidades solo de Heraklion y Lasithi). Los nombres griegos de OSM están
  en genitivo: se toma el más parecido (Τυμπάκι → Τυμπακίου).
* **HEDNO:** no se lee WebAPE (pendiente de permiso). Una exportación de sus
  márgenes entra con `--hedno-csv` (`grid_data.read_node_capacity_csv`,
  emparejada con OSM como un fichero de distribuidora española).
* **Red:** OSM no tiene líneas MT en ninguna unidad alrededor de Tympaki;
  barra de 20 kV supuesta en las subestaciones AT/MT, como en FVG. Las
  líneas del socio que OSM no tiene se añaden como `partner:<n>`.
* **Zona horaria:** FVG y Portugal heredaban `Europe/Madrid`; ahora
  `Europe/Rome` y `Europe/Lisbon`. Creta, `Europe/Athens`.
* **Pendiente:** parcelas y cultivos de HMU; permiso o
  exportación de HEDNO; reglas de conexión BT/MT de Grecia (ahora las de
  España).

**Desviaciones respecto al plan (F9b):**

* **Fase nueva**, a raíz del descargador que aportó el usuario el
  2026-11-11. Ahora Portugal tiene terreno; en F4b había quedado aplazado.
* **El descargador no se copia.** dgtcd_downer es GPL-2.0 y greenshadow
  EUPL-1.2. Hasta el 2026-11-20 se ejecutaba como programa aparte desde la
  copia del usuario (`DGTCD_DOWNER`); desde entonces `pt_data.CDDClient`
  habla con el CDD directamente, con lo aprendido de él (inicio de sesión,
  búsqueda STAC) y sin su código. La cuenta va en `DGT_CDD_USERNAME` (o
  `DGT_CDD_USER`) y `DGT_CDD_PASSWORD`.
* **Enlaces de un solo uso.** Cada enlace de descarga que devuelve la
  búsqueda sirve una vez y redirige a una URL firmada del almacén de
  objetos, válida una hora; cada fichero se vuelve a buscar por su id justo
  antes de bajarlo.
* **Fecha de vuelo.** La cabecera de los LAZ lleva la fecha del proceso
  (2025-01-22 en Évora), no la del vuelo (2024-04-16); `lidar_survey_dates`
  lee el tiempo GPS de los puntos.
* **Tejados (2026-11-20).** La etapa de tejados de Cataluña pasó a
  `pipelines/lidar_roofs.LidarRoofs`, que comparten Portugal y FVG: los
  tejados salen de la clase de edificio del LiDAR y su uso de los edificios
  de Overture, donde OSM lo etiqueta (9 de 809 en Ervedal). Las huellas de
  Overture no corrigen la clasificación: el modo `strict` quitaría los
  edificios del LiDAR que Overture no tiene.
* **Ortofotos y edificios.** El CDD también da las ortofotos
  (`ORTOS-1995` a `ORTOS-2025`, 25 cm desde 2018, RGB + NIR, COG de hojas
  de 8 x 5 km; la de 2025 volada del 29 de marzo al 26 de julio), leídas por
  ventanas (`orthophoto.dgt_orthophoto`), y un mapa nacional de
  construcciones sacado del LiDAR (`MAPACONST-2024`, 4,2 millones de
  huellas) cuya descarga fallaba en el servidor ("S3 client not
  configured") el 2026-11-20.
* **Teselas por cabecera.** Los LAZ se encuentran por la extensión de su
  cabecera (`pt_data.laz_index`), no por su nombre, y deben cubrir el 98 %
  del área y su margen.
* **Área por freguesia** (CAOP 2025, servicio ArcGIS público de la DGT).
  Avis tiene 606 km², quince veces Alpicat. El usuario eligió una freguesia
  a 0.5 m: Alcórrego e Maranhão, 129 km², donde está la subestación de
  Maranhão, la única con margen publicado.
* **Tejados desde 2026-11-20** en Portugal (ver arriba): el caso
  UC-ALT-02 (cubiertas) corre en el pueblo de Ervedal, aún no en una
  freguesia entera.
* **El reintento HTTP** de F9 pasa a `utils.http_get`. Lo usan el catastro
  italiano, el GeoServer de FVG y la CAOP, que también responde 500 a veces.
* **Pendiente:** cuenta del CDD para la descarga y la ejecución de energía.

**Desviaciones respecto al plan (F9):**

* **Cultivo del mapa de cultivos de la UE**, no de la declaración. Las
  declaraciones (AGEA/SIAN, capa "Superfici ammissibili" de Eagle FVG) no
  están en el GeoServer público de la región (`serviziogc.regione.fvg.it`,
  1.139 capas revisadas). Eagle solo las sirve a través de su propio
  visor, y no se ha leído su servicio interno.
  - Se usa EUCROPMAP 2022 (JRC, 10 m, CC BY 4.0), leído por ventanas sobre
    HTTP, con la pureza de la clase en la parcela (`crop_purity`; por debajo
    de 0.6 el cultivo es desconocido, §7.7).
  - Su clase 300 junta bosque y leñosos, así que las viñas y frutales salen
    de la CTRN 1:5000, 1.ª edición (1997–2003), con al menos la mitad de la
    parcela cubierta.
* **Parcela catastral**, no recinto agrícola. El WFS de la Agenzia delle
  Entrate:
  - rechaza recuadros con más de seis decimales;
  - rechaza algunos recuadros enteros ("Richiesta non valida"), que se
    dividen en cuartos, hasta tres niveles;
  - a veces tarda más de 180 s, así que se reintenta;
  - incluye calles y aguas (`STRADA…`, `ACQUA…`) que se solapan con las
    parcelas, y se quitan.
* **Capas regionales que el plan no preveía**, todas en el GeoServer:
  - `RIS_ENERG:imp_ftv_agriftv`: plantas FV y agrivoltaicas autorizadas o en
    trámite (AUE), con perímetro y potencia. Responde a la petición de
    proyectos de la sesión de datos de FVG y sirve para la carga acumulada
    frente al techo del 3 % de la LR 2/2025.
  - `CER:COMUNI_CRITICI`: municipios con conexión crítica, 32 de 215.
  - `CER:AREECONVENZIONALI_CP`: áreas de influencia de las cabine primarie
    del GSE, las que preveía §6.2.3.
  - `SITI_PROT:PRATISTABILI`: prados estables naturales de la LR 9/2005,
    excluidos (`pv_excluded`).
* **Red sin capacidad.** `available_mw` queda en NaN; en su lugar:
  - la lista de inversión de flujo 2025 de e-distribuzione (PDF → CSV, toda
    Italia), casada con OSM por nombre;
  - el área de la cabina primaria.

  Los PDF de e-distribuzione y Terna del 21/04/2026 dan cifras regionales,
  pero no por nudo, y no se leen.
* **Barra de MT supuesta a 20 kV** en las cabine primarie que OSM etiqueta
  solo con 132 kV (`osm_grid_layers(assume_mv_kv=)`, solo para FVG). Sin
  ella, una planta de MT no encontraba punto de conexión.
* **LiDAR desde la nube de IRDAT** (2026-11-17; antes, a mano desde Eagle
  FVG). IRDAT respondió con dos enlaces compartidos con contraseña en
  `irdatcloud.regione.fvg.it` (toda la región salvo la provincia de
  Trieste): los LAZ (`Ort_{código}.laz`, alturas ortométricas) y el DTM de
  0,5 m (`Ort_DTM_{código}.asc`).
  - El pipeline lee el índice de teselas (`GRIGLIEGEO:QU_LAS_LIDAR_FVG`) y
    descarga por WebDAV las que faltan (`fvg_data.download_fvg_laz`). Pide
    cada fichero por nombre: el listado WebDAV se corta hacia las 12.000 de
    38.000 teselas.
  - Tokens y contraseñas en `FVG_LAS_SHARE`/`FVG_LAS_PASSWORD` y
    `FVG_DTM_SHARE`/`FVG_DTM_PASSWORD`, nunca en el repositorio.
  - Lo que siga faltando va a `lidar_tiles_missing.csv` y el pipeline se para
    en el terreno, después de parcelas y red.
  - El DTM oficial no se usa (el DEM sale de los puntos de suelo, como en
    Cataluña); `fvg_dtm_tiles` y `download_fvg_dtm` lo descargan.
  - Pradamano necesita 160 teselas, voladas el 2020-06-23.
  - El vuelo deja la vegetación baja sin clasificar: sobre las viñas de
    Pradamano el 70-77 % de los puntos son clase 1, que el constructor
    descarta. FVG la lee como clase 3 (`UNCLASSIFIED_AS_LOW_VEGETATION`);
    las filas pasan de 1 a 66 parcelas plantadas.
  - Las viñas de FVG van a 2,5-4 m: la banda de SIGPAC (VI, hasta 3,5 m)
    las rechazaba. Fuera de España cada `crop_group` leñoso tiene su banda
    (`CROP_GROUP_SPACING_PRIORS`, viña 1,8-4,5 m).
  - Muchas viñas del CTRN (1997-2003) ya son tierra arable en 2020.
* **El terreno LiDAR del pipeline catalán pasa a `pipelines/lidar_terrain.py`**
  y lo usan las dos regiones, sin cambios.
* **Sin tejados en FVG:** no hay catastro de edificios ni detector
  conectados para la región, y el caso de uso es agrivoltaico.
* **Municipio de prueba:** Pradamano (Udine), del clúster de Udine Sud que
  cita la sesión de datos de FVG (6.6 % de la superficie agraria
  comprometida frente al 3 %).

**Desviaciones respecto al plan (F8):**

* **Sin token de ENTSO-E todavía:** la API responde 401 sin él. El código
  está probado con documentos A44 sintéticos (resolución horaria y
  cuartohoraria, curva A03, acuse sin datos) y con el formato de exportación
  CSV de la web; falta una descarga real. Con `ENTSOE_API_KEY` definido,
  `download_entsoe_prices("ES", 2023)` la hace y la guarda en caché.
* **El precio fijo sigue siendo el valor por defecto**, como pidió el usuario
  (`price_mode="fixed"`, 40 €/MWh, configurable con `--price`). Con
  `price_mode="fixed"` los resultados de Alpicat no cambian: el VAN de la
  parcela de ejemplo sigue en 883 k€.
* **Captura por clase de orientación**, no por píxel ni por escenario: se
  calcula sobre el perfil horario AC del punto de referencia, el mismo que
  da los factores de pérdida. Una tienda o una planta con varias caras toma
  la media de sus caras ponderada por energía.
* **Monte Carlo:** el sorteo de precio escala el precio propio de cada
  escenario por (sorteo / precio fijo), en vez de sumar un precio absoluto.
  Con precio fijo es idéntico al de F6.
* **Comprobación en Alpicat** con un precio sintético en forma de curva de
  pato (media 71 €/MWh, mínimo a mediodía), no un precio real:
  - la valla vertical en filas N-S captura 58 €/MWh;
  - los seguidores, 53;
  - las mesas fijas al Sur, 50;
  - las tiendas E-O, 49.

  Con precio de captura la parcela de ejemplo pasa de `pv_fixed_EW_9.3m` a
  `pv_fixed_NS_10.4m`. Las cifras dependen del precio sintético y no van al
  manual.
* **Fuera de alcance:** la política agrícola de `apv_overhead_tracking`
  (perfil de seguidor normal), el recorte de exportación sin precio y los
  tejados (sin ingresos).

**Desviaciones respecto al plan (F7):**

* Manual en `docs/manual/` (15 ficheros, en inglés), 62 figuras en
  `docs/images/manual/` y 40 tablas generadas, todas por
  `helpers/build_manual.py`. `--check` (y `tests/test_manual.py`) falla si:
  - un capítulo enlaza una figura que no existe, o una función
    (`[`modulo.funcion`](../../greenshadow/modulo.py)`) que ya no existe;
  - una tabla generada no coincide con los catálogos y el código;
  - un sistema de `ROOFTOP_SYSTEMS` o `DEFAULT_SYSTEMS` no tiene ficha
    (título, sección, planta y tabla).
* **Sin la ejecución de Alpicat**, las figuras y tablas `_alpicat` se dejan
  como están, en vez de rehacerse con los casos sintéticos de los tests:
  están en el repositorio, y `--check` solo las compara cuando la ejecución
  está en disco (`--alpicat`, `GREENSHADOW_ALPICAT`). El resto sale solo de
  los catálogos y la librería, así que el check corre en integración
  continua.
* **Luz al cultivo:** figuras y ejemplo numérico de `R` con un año de cielo
  despejado en Alpicat (`hourly_sun` sin meteorología), reproducible sin
  datos. Sobrestima el haz y por tanto la sombra respecto a la meteorología
  ERA5 que usa el planificador.
* **Secciones:** inclinaciones ilustrativas en las cubiertas (teja 30°,
  chapa 10°, rack 30°, tienda 10°). Los sistemas sobre filas se dibujan
  sobre un frutal a 4 m o con calles de 6.5 m. La envolvente del tractor es
  de 2.5 × 3 m, en rojo si no cabe (cabe bajo 4.5 m, no bajo 2.75 m). Sin
  tractor en pastoreo ni en calles de plantación.
* **Esquemas en mermaid en vez de imagen:** la cadena (capítulo 1 y
  `docs/README.md`) y el esquema de salidas.
* **Respuesta a la sombra:** la figura dibuja tres variantes (optimista,
  central, pesimista) desde el YAML. El planificador solo usa la central y
  la pesimista.
* **Figuras del plan no dibujadas o sustituidas:**
  - autoconsumo frente a potencia: no hay autoconsumo (decisión del
    2026-11-09);
  - mapa de calidad de OSM: barras por municipio, porque la ejecución no
    guarda los contornos de los municipios vecinos;
  - mapa de cobertura por piloto: tabla;
  - ejemplo de reparto secuencial en un nudo: demanda, capacidad publicada
    y lo que cabe por nudo en Alpicat;
  - razones frente a las guías italianas: tabla.
* **Razones de capex frente a las guías italianas** (1.6 : 1.25 : 1): el
  orden se mantiene, pero salen 2.19 : 1.56 : 1. Las estructuras y la obra
  son las de las guías, mientras que los módulos de 2026 cuestan mucho menos
  que los de 2022.
* **Versión en castellano:** no hecha (era opcional).
* Al escribir el manual se corrigieron frases anteriores al precálculo de la
  conexión:
  - `crop_light.md` §4: la red ya no recorta `S_build`;
  - `crop_light.md` §6 y §9: `win_rate` ya no figura como "pendiente de F6";
  - `grid_connection.md` §1: la conexión no entra en `capex_grid_eur`;
  - docstring de `Economics`.

**Desviaciones respecto al plan (F6):**

* `win_rate` sin revalorar: el VAN es lineal en cada incertidumbre, así que
  cada muestra lo mueve entre los VAN a costes altos, centrales y bajos
  (cuantil común a todas las partidas), por el precio (triangular 30–40–54
  €/MWh por defecto) sobre la energía descontada, y por la respuesta del
  cultivo (triangular, moda en la central) sobre el margen agrario. Muestras
  comunes a todos los escenarios y parcelas (mismo mercado). Ganador por VAN
  (no por el `criterion`); `win_rate_compliant` entre los factibles.
* **Decisión del usuario (2026-11-10): la conexión se precalcula, no se
  evalúa.** greenshadow calcula para cada edificio y parcela toda la
  información de conexión (nivel, nudo, distancia, coste en tres variantes,
  pérdida de línea, capacidad publicada, `connected_share`, variante con
  límite de vertido `cap_*`), pero nada de ello cambia el valor del
  escenario ni la elección del mejor: lo evaluará la web, donde el usuario
  selecciona una parcela y todas las suyas (o las que le interesen), traza
  la conexión desde ahí y calcula el sistema óptimo para esa selección. Por
  eso se **descarta la agregación de parcelas (§6.4)** y se retiran de la
  valoración el recorte por capacidad, la elección `grid_sizing` y la
  revaloración secuencial (F3b): el modo secuencial solo registra el nudo
  que obtendría cada mejor escenario (`seq_*`) y la factibilidad ya no
  depende de la red.
* Alpicat con la conexión fuera de la valoración: 764 parcelas con el mejor
  de VAN > 0 (813 MWp, campo FV en 812); 363 con un escenario factible de
  VAN > 0 (242 MWp); `win_rate` mediano del mejor 0.83. La ejecución
  completa del pipeline queda en `docs/example_run_alpicat.md`.

**Desviaciones respecto al plan (F5):**

* Sistemas nuevos: `apv_overhead_st`, `apv_overhead_low`,
  `apv_overhead_tracking` y además `apv_rows_overhead_st` (semitransparente
  sobre las filas existentes: el caso de los frutales de Alpicat con malla
  antigranizo). Módulo semitransparente 30 % (`semi_transparent_30`). Todos
  `traced_only`: con `agronomy="legacy"` no se trazan, y los ajustes antiguos
  siguen reproduciendo F2.
* No se añaden `thermal_u` ni `dc_ac_ratio` por sistema (vienen del
  `LossModel` común, como en F2). La eficiencia por sistema es la de su
  tecnología sobre la del módulo de referencia (`efficiency_scale`): 0.7 para
  el semitransparente.
* Política de prioridad agrícola: las horas en modo agrícola son las de más
  directa sobre el suelo dentro del calendario del cultivo; el seguidor se
  pone de canto (limitado a ±60°). Bisección (10 pasos) sobre la fracción
  hasta que `R_pesimista ≥ 0.60` con la fracción edificable de la parcela.
  La pérdida de energía sale de un modelo POA sencillo con la meteo horaria
  (directa por el ángulo en la sección, difusa por la inclinación), no del
  basis de seguimiento.
* Resultados en Alpicat: 1,432 escenarios nuevos; el semitransparente sobre
  filas pasa a ser el mejor factible en 185 parcelas (luz perdida 0.39 frente
  a 0.55); el seguidor cumple la regla siguiendo al sol en 515 de 534
  escenarios; ninguno de los sistemas nuevos tiene VAN > 0 a 40 €/MWh.

**Desviaciones respecto al plan (F4b):**

* `parcel_sources.py` (no `rural_parcels.py`): esquema `PARCEL_COLUMNS`
  alineado con fiboa y adaptadores `SigpacAdapter`, `FiboaAdapter`,
  `PortugalAdapter`. Correspondencia HCAT → cultivo por **prefijo más
  largo** en `crop_mappings/hcat.csv` (montado de encina/alcornoque →
  pastoreo). No se reindexan `SIGPAC_USE_MARGIN_EUR_HA` ni
  `SIGPAC_USE_SHADE_RESPONSE` por `crop_group`: el planificador toma
  `crop_group` cuando no hay declaración española, y fuera de SIGPAC el
  margen de base es el del cultivo en `crops.yaml`. Alpicat idéntico.
* Portugal, parcelas: IFAP iSIP vía el espejo GeoParquet de Fields of the
  World en source.coop, leído en remoto con DuckDB por la columna `bbox`
  (Avis en 11 s). Regadío desconocido.
* Portugal, red: `capacidade-rececao-rnd` de E-REDES **no tiene coordenadas
  ni áreas de influencia** (el plan las suponía): solo nombre y concelho.
  Cada subestación se sitúa en la subestación OSM de nombre más parecido a
  < 5 km de su concelho (similitud ≥ 0.75; polígonos de concelho de
  E-REDES). Los 72,434 postos de transformação de E-REDES, con coordenadas,
  sustituyen a los CT de OSM. Asignación por distancia, como en España.
* **"Ejecuta parcelas y red de punta a punta"**: sin pipeline de terreno
  para Portugal (aplazado por el usuario), las parcelas no se trazan sobre
  irradiación. `grid_connection.screen_parcels` y
  `helpers/screen_parcels_grid.py` conectan una planta nominal por parcela
  (1 MWp/ha, tope en la mayor planta de MT) sola, en secuencia y sin
  restricción. Avis: 11,146 campos agrícolas, 8,321 cribados; Maranhão
  (4 MVA en 30 kV) es la única capacidad publicada y toda la demanda de MT
  converge en ella.
* La red de Portugal usa las reglas de conexión españolas
  (`grid_rules_assumed`), pendientes de verificar con el socio (pregunta 4).

**Desviaciones respecto al plan (F4):**

* **Cultivo declarado de la PAC** (sugerencia del usuario, 2026-11-10): el
  FEGA publica por municipio el cultivo declarado del SIGC (servicio Atom,
  CC BY 4.0, campaña anterior): `PARC_PRODUCTO`, `CULTSECUN_PRODUCTO` (segundo
  cultivo del año, desde 2025), `PARC_SISTEXP`. `load_spanish_declared_crops`
  y `attach_declared_crops` dan a cada recinto la línea dominante (pureza =
  su parte de lo declarado; < 0.6 → respuesta pesimista);
  `data/crop_mappings/es_fega_producto.csv` asigna 350 de los 889 códigos a
  los cultivos del catálogo (nuevo `grain_legumes`). El segundo cultivo se
  traza en sus meses y se promedia. Sin declaración (o barbecho, forestal,
  ornamental, cítricos ...), el uso SIGPAC: TA → cereal (en Alpicat el TA de
  regadío es sobre todo cebada), FY → frutal de hueso (194 de 302 ha
  declaradas), PR/PS/PA → pastoreo, OV → olivo, FS/FL → almendro, TH →
  hortícolas, VI → viña. `crop_source`: `declaration` o `land_use`.
  El cultivo declarado gana el **margen de base** de la parcela (no el de
  `crops.yaml`): el escenario se valora por lo que la FV quita, no por un
  cambio de cultivo. El margen de `crops.yaml` solo cuenta con
  `crop_assignment="catalogue"`.
* Trazado 2D: rayo directo contado en forma cerrada sobre filas periódicas
  (`τⁿ`), difusa isótropa por 90 direcciones (cuerdas cruzadas), 50
  franjas; seguidores con retroceso propio. Horas: la meteo horaria que ya
  lee el planificador (sin ella, cielo claro con pvlib); la tabla solar del
  basis no sirve porque es anual, sin meses. Validado contra
  `pvlib.bifacial.utils._unshaded_ground_fraction` (< 0.5 %).
* La respuesta se aplica **franja a franja** y se promedia (no sobre la
  reducción media). Luz tomada a `eval_height_m` (suelo en herbáceos, media
  copa en leñosos; en filas existentes, la mitad de la altura de copa
  detectada). Las mesas en calles bajo la media copa no la sombrean.
* `agronomy="legacy"` conserva `_crop_effect`, `DEFAULT_CROPS` y la fórmula
  de margen anterior (test 6: Alpicat idéntico a F2 con los ajustes
  antiguos). `R` aplica `y_rel` solo al área construida (antes se aplicaba
  también fuera); un campo FV conserva el anillo fuera del área edificable.
* `land_loss_ok` de la selección usa el límite de un marco
  (`land_loss_framework`, `cat_2024` por defecto). `FV_standard`: el campo
  fijo Sur de la propia parcela (filas E-O, 30°) a η = 0.20; sin él,
  `fv_ratio` NaN y `it_2022` no se cumple. Pastoreo = ganadería para la
  altura de `it_2022_advanced`.
* `win_rate` (Monte Carlo) queda para F6; la robustez es la de construcción
  (costes centrales y factible con la respuesta pesimista). Frente de
  Pareto como columna `pareto` por parcela.
* Matriz cultivo × sistema sobre la **parcela tipo** de la ejecución (su
  fracción construida mediana): luz, rendimientos, `R_low`, cumple sí/no,
  kWh/kWp mediano y VAN mediano donde se evaluó ese cultivo.
* Cultivos añadidos a la tabla del plan: melocotonero y soja con perfil
  propio; `forage` sin uso SIGPAC (el TA de regadío se asigna a maíz).
* Resultados en Alpicat (declaraciones 2025 en 372 parcelas): 7,081
  escenarios en 823 parcelas (antes 39,934 con todos los cultivos; 14
  parcelas pequeñas de PR quedan sin escenario). El mejor sin restricción es
  FV en 730 parcelas; 728 tienen algún escenario factible, 69 con VAN > 0
  (9.4 MWp); mantener la actividad agraria cuesta una mediana de 124 k€ de
  VAN frente al mejor campo FV. Viables (VAN > 0) pasan de 424 a 297 porque
  ya no se valora cambiar a hortícolas o bayas. Las declaraciones cambian el
  mejor escenario factible en el 28 % de las parcelas.

**Desviaciones respecto al plan (F3b):**

* `GridConnector` (en `grid_connection.py`) en vez de una función
  `assign_connection_nodes`: guarda los árboles espaciales y la caché de
  candidatos por sitio, y lo usan los dos planificadores
  (`plan_parcel_pv_scenarios(grid=...)`, `value_rooftop_scenarios(grid=...)`).
  Sin `grid`, nada cambia (test 6 intacto).
* **"La capacidad insuficiente limita la potencia"** se implementa como
  `connected_share`: con cualquier método, la planta se recorta a lo que
  admite su nudo, y la parte no construida de la parcela sigue como hoy
  (mezcla lineal: potencia, energía, vallado y área monitorizada × s; el
  margen agrario `s · escenario + (1 − s) · base`; los costes fijos no
  bajan). Un escenario con s = 0 (nudo 0) no se valora (`grid_connectable`
  False, economía NaN) y no entra en el ranking. La planta recortada conserva
  nivel y línea de la planta entera.
* `least_cost` sin ningún candidato con sitio: elige el de más capacidad
  disponible (y, a igualdad, el más barato) y recorta.
* Candidatos MT: barras MT de subestaciones primarias **con capacidad
  publicada** (si alguna del entorno la tiene; las de OSM sin cruce son de
  cliente o de generación), y derivaciones en líneas MT de OSM **solo si su
  red llega a una subestación** (a < 200 m), de la que heredan capacidad. Una
  línea suelta no es candidata.
* BT: CT de OSM a < 500 m; sin ninguno, longitud supuesta (edificio 30 m,
  parcela 150 m; `connection_distance_assumed`). Capacidad BT siempre
  desconocida.
* Voronoi = subestación más cercana (es la misma asignación); las celdas se
  dibujan aparte (`voronoi_cells`, `grid/voronoi_cells.gpkg`).
  `service_area` admite polígonos propios (`node_id`); en España no hay
  fuente, recae en Voronoi. `feeder` recae en Voronoi donde la MT de OSM es
  incompleta.
* `mv_topology_incomplete` por sitio: densidad de MT en un círculo de 5 km
  (mismo umbral 0.5 km/km² que `osm_quality` por municipio), no el municipio.
* Pérdida de la línea de conexión (`line_loss`): aluminio trifásico (BT
  240 mm² a 400 V; MT LA-110 aéreo o 240 mm² subterráneo a 25 kV) × razón
  I²R anual del sitio. Sustituye la constante `mv_line` de F1 y añade la de BT
  (`loss_grid_line`). Con `performance_ratio` no se toca la energía.
* Líneas MT: aéreas en parcelas, subterráneas en edificios. Los edificios
  hasta 15 kW AC usan su propio suministro (`LV_internal`).
* Modo secuencial solo sobre el mejor escenario de cada parcela, por orden del
  criterio, revalorado con la conexión que obtiene (columnas `seq_*` de
  `parcel_pv_best`). Los tejados, solo independientes. No se pasa al segundo
  mejor escenario de la parcela, solo al siguiente nudo.
* Nuevas reglas en `grid.ES`: radios de búsqueda, `routing_factor` 1.3,
  longitudes BT supuestas, tensión y secciones de las líneas. La garantía de
  acceso (40 €/kW) es un depósito devuelto: no se costea.
* `Economics.fixed_project_cost_eur` se suma a la conexión calculada (por
  defecto 0).
* Añadido tras la revisión (2026-11-10): **dimensionado a la red**
  (`grid_sizing`): potencia máxima (`max_production`) o límite de vertido al
  nivel inferior (`export_cap`: 100 kW, o `mv_max_kw` por encima),
  conservando los módulos y perdiendo la energía por encima del límite
  (curva horaria `export_kept_*` de los factores de sitio); `best` valora las
  dos y se queda con la mejor. Y un modo **`unconstrained`** (la capacidad no
  limita) con la **demanda por nudo** (`connection_demand`): dónde haría
  falta capacidad nueva. Alpicat: 291 → 424 parcelas viables con `best`; sin
  restricción, 491, pidiendo 199 MW a Segrià, 82 a Raimat y 27 a Lleida (los
  tres publican 0).

* Resultados en Alpicat (parcelas 2023, cadena de pérdidas, `least_cost`):
  los 30,338 escenarios MT conectan a Lleida Est 25 kV (16.44 MW) a
  8–13.5 km (mediana 0.84 M€ de conexión): los nudos de e-distribución más
  cercanos publican 0 MW. Ningún CT de OSM a < 500 m: BT siempre supuesta
  (150 m). Parcelas con mejor escenario de VAN > 0: 801 sin red → 291 con red
  independiente (269 BT, 22 MT; 795 → 161 MWp) → 272 en secuencial (49 MWp);
  el mejor cambia en el 52 %; la agrivoltaica gana en 417 (antes 354). En
  secuencial Lleida Est se llena con 3 parcelas. Tejados: 706 dentro del
  edificio, 545 BT, 87 MT (> 100 kW AC, línea enterrada a Lleida Est, LCOE
  mediano 48 → 559 €/MWh): falta dimensionar a la red (limitación de
  vertido), anotado como limitación.

**Desviaciones respecto al plan (F3a):**

* Las fuentes de red (extractos de Geofabrik de los pilotos, distribuidoras
  con su página y patrón de fichero, capas de la CNMC) van en un YAML propio,
  `greenshadow/data/grid_sources.yaml`, no en el catálogo de costes.
* El **mapa de la CNMC es público** (comprobado el 2026-11-09): la
  configuración de la Experience y las capas `FeatureServer`
  (`Generacion_en_Distribucion`, `Generacion_en_Transporte`,
  `Capacidad_Periodo`) responden sin token. Se lee entero
  (`fetch_cnmc_capacity`) y sirve para las distribuidoras sin fichero propio
  (en Alpicat, Electra Redenergia en Lleida Est) y para los nudos de Red
  Eléctrica. El ítem no declara licencia; la CNMC avisa de que no es
  vinculante. Cierra la pregunta abierta 5.
* El fichero de e-distribución se descarga sin navegador
  (`latest_dso_file` lee la página y toma el más reciente); `local_file`
  sigue valiendo pasando la ruta.
* En el fichero real las columnas 2–3 (*Provincia*, *Municipio*) son
  **códigos INE**, y los nombres van en las dos últimas. La inferencia del
  huso usa el código INE contra los límites municipales (teselas censales de
  hypercadaster disueltas). Todo el fichero de Cataluña está en el huso 30
  (extendido), no en el 31; las 1,838 filas cruzables con la CNMC caen a
  < 1 mm de su geometría.
* Radio de recorte por defecto **15 km**, no 2 km: F3b busca conexión en MT
  hasta 15 km (§6.3) y las subestaciones de Alpicat están en los municipios
  vecinos.
* El cruce OSM ↔ distribuidora es uno a uno **por distribuidora**: la
  posición de 220 kV de Red Eléctrica y la barra de 25 kV de e-distribución
  en el mismo recinto comparten huella OSM.
* Subestaciones excluidas como nudo: además de `traction`, las de operador
  ferroviario sin etiqueta (Adif, FGC ...), `transition`, `converter`,
  `generation` e `industrial`. Sin tensión ni etiqueta, una huella de menos de
  400 m² es un CT.
* Umbral de cobertura MT: `min_mv_km_per_km2 = 0.5` (supuesto). Solo 41 de
  los 947 municipios catalanes lo alcanzan; Alpicat tiene 0 km de MT en OSM.
* Alpicat: todos los nudos de e-distribución en 15 km publican 0 MW
  disponibles; solo Lleida Est (Electra Redenergia, CNMC 2026-09) tiene
  65.5 MW en 132 kV y 16.4 MW en 25 kV.

**Decisiones ya tomadas (rev. 2):**

1. Módulos: las medidas estandarizadas de la industria (§2.2), no 2.0 m.
2. Red: obtener la topología de OpenStreetMap (extracto de Geofabrik leído
   con pyrosm, como los puntos de interés de hypercadaster_ES) y la capacidad de los ficheros
   de las distribuidoras y de la CNMC, con adaptadores por país para los otros
   tres pilotos; vincular cada edificio y parcela a un nudo por coste mínimo
   factible, con Voronoi como alternativa (§6).
3. Cultivo: se mantiene siempre el declarado (SIGPAC en Cataluña); el modelo
   de cultivos se independiza de SIGPAC para poder usar las fuentes de
   Friuli-Venezia Giulia, Alto Alentejo y Creta (§7.7).

**Idioma del código:** docstrings, comentarios y docs nuevos en inglés, como el
resto del repositorio. Este plan está en castellano.

---

## 0. Punto de partida (lo que ya existe y no hay que rehacer)

| Pieza | Dónde | Qué hace hoy | Hueco que cubre este plan |
|---|---|---|---|
| Módulos | `dimensionate.PVModuleSpec`, `DEFAULT_MODULES` (2.30, 2.20, 1.78 × 1.14 m) | Tamaño y potencia; potencia = área × eficiencia si no se da | No hay tecnología (opaco / bifacial / semitransparente), ni coste, ni coef. de temperatura. Los tamaños no coinciden con los formatos estándar actuales (§2.2) |
| Tejados | `dimensionate.plan_pv_strings_in_buildings`, escenarios `coplanar`, `south_00..35`, `best` | Capacidad y producción | Sin economía, sin pérdidas desglosadas, sin racks Este-Oeste, sin conexión |
| Parcelas | `parcel_pv.plan_parcel_pv_scenarios`, `MountingSystem`, `CropProfile`, `Economics`, `project_cashflows`, `_crop_effect`, `_value`, `_rank` | 10 sistemas, 6 cultivos, VAN/TIR/LCOE/LER, mejor escenario por criterio | Capex plano €/Wp por sistema; sin coste de conexión (`fixed_project_cost_eur=0`); luz al cultivo por fracción de cubierta (no trazada); **ninguna restricción de pérdida de cosecha**; sin módulos semitransparentes |
| Pérdidas | `performance_ratio=0.80` en ambos planificadores | Un único factor | Sustituir por una cadena de pérdidas explícita, con temperatura y recorte calculados por sitio |
| Clima | `weather.load_ERA5Land_with_direct_radiation`, tabla solar (`shader.read_sun_table`) | GHI/DNI/DHI horario y posiciones solares | Falta temperatura del aire y viento para el modelo térmico (ERA5-Land `t2m`, `u10`, `v10`) |
| pvlib | Importado dentro de funciones en `shader.py`, `parcel_pv.py` | Separación DNI/DHI, seguidores | No está en `INSTALL_REQUIRES`: añadirlo al extra `solar` o como dependencia. Igual con `pyrosm` (la usa hypercadaster_ES para OSM): nuevo extra `grid` con `hypercadaster_ES` y `pyrosm` |
| Tests | `docs/parcel_pv.md` cita `test_parcel_pv.py`, pero no hay carpeta `tests/` en el repo | — | Crear `tests/` (TODO.txt: «Create the unary tests») |

**Regla de oro:** no romper la API. Todo parámetro nuevo tiene un valor por
defecto que reproduce el comportamiento actual o lo mejora de forma
documentada. `performance_ratio` sigue aceptándose: si se pasa, sustituye a la
cadena de pérdidas y se emite un `DeprecationWarning` suave.

---

## 1. Principios de diseño

1. **Catálogo como datos, no como código.** Costes, pérdidas, cultivos y
   umbrales normativos viven en ficheros versionados
   (`greenshadow/data/pv_catalogue_2026.yaml`, `crops.yaml`, `grid_sources.yaml`) cargados en
   dataclasses congeladas. Cada valor lleva `low`, `central`, `high`, `unit`,
   `source`, `date`. Los dataclasses actuales siguen funcionando como
   alternativa en Python.
2. **Rangos, no números.** Toda magnitud incierta se propaga como
   (bajo, central, alto). Los resultados por escenario salen con las tres
   variantes para VAN, LCOE y rendimiento relativo del cultivo; la restricción
   agronómica (§7) se evalúa en el caso **pesimista**.
3. **Pérdidas por sitio, una sola vez.** Los factores que dependen del tiempo
   horario (temperatura, recorte del inversor, IAM, pérdidas I²R ponderadas)
   se calculan con pvlib una vez por ejecución y por tipo de montaje sobre un
   píxel de referencia sin sombra, y se aplican como factores al valor anual
   por píxel que ya da la base. No se hace simulación horaria por módulo.
4. **Trazabilidad.** Cada escenario de salida incluye `catalogue_version` y el
   desglose de capex, pérdidas y conexión, para poder auditar cualquier número.
5. **Todo lo económico y agronómico es provisional** hasta calibrarlo con
   datos regionales (RECAN/ECREA, resultados económicos de explotaciones del
   DARPA, precios de instaladores). Se documenta como tal.

---

## 2. Catálogo de tipos de sistema

### 2.1 Tecnologías de módulo (`ModuleTech`, nuevo, en `pv_catalogue.py`)

| Clave | Descripción | Eficiencia STC | Bifacialidad | Transmitancia τ (a la luz) | γ_Pmp (%/K) | Uso |
|---|---|---|---|---|---|---|
| `topcon_mono` | Silicio n-type TOPCon, vidrio-backsheet, opaco | 0.215–0.225 | 0 | 0 | −0.30 | Tejados, campo fijo |
| `topcon_bifacial` | Silicio TOPCon vidrio-vidrio, opaco | 0.215–0.225 | 0.75–0.85 | ~0.02 (entre células) | −0.30 | Campo, seguidores, elevado, vertical |
| `semi_transparent_20/30/40` | Vidrio-vidrio con células espaciadas | `eff_opaque × (1 − τ)` | 0.6–0.8 | 0.20 / 0.30 / 0.40 | −0.30 | Agrivoltaica elevada sobre cultivos exigentes en luz |

* El semitransparente no es otro silicio: es el mismo con menos células por
  m². Su potencia por módulo baja en proporción `(1 − τ)` y su coste por Wp
  sube (menos Wp por el mismo vidrio, marco y estructura). Coste por Wp
  modelado como `cost_glass_frame_m2 / (eff × 1000) + cost_cells_wp`.
* La transmitancia afecta a la luz del cultivo (§7.2), no a la del módulo.

### 2.2 Tamaños (`PVModuleSpec`)

Ampliar `PVModuleSpec` con `tech: str`, `cell_format` y `peak_power_kw` por
defecto según tecnología.

Formatos estándar. En julio de 2023 nueve fabricantes (Canadian Solar, Risen,
JA, Jinko, LONGi, TW Solar, Trina, Astronergy, DAS) acordaron el formato
2382 × 1134 mm para módulos de oblea rectangular, con taladros de montaje
normalizados, y remitieron los formatos 182 y 210 a la especificación
T/CPIA 0003-2022. El ancho de 1134 mm es común a todos ellos. Catálogo por
defecto (sustituye a `DEFAULT_MODULES`, uno a uno):

| Nombre nuevo | Sustituye a | L × A (mm) | Células | Potencia orientativa TOPCon 2026 | Segmento |
|---|---|---|---|---|---|
| `1762x1134` | `1.78x1.14` | 1762 × 1134 | 48 × 210R (o 54 × 182) | ~450–475 Wp | Residencial |
| `2278x1134` | `2.20x1.14` | 2278 × 1134 | 72 × 182 | ~580–600 Wp | C&I, suelo |
| `2382x1134` | `2.30x1.14` | 2382 × 1134 | 66 × 210R | ~620–645 Wp | Estándar acordado 2023; suelo y agrivoltaica |

Opcionales en el catálogo, desactivados por defecto: `1722x1134` (54 × 182,
residencial antiguo, ~430–445 Wp) y `2384x1303` (66 × 210, utility,
~700 Wp; pesado para tejado y para estructuras elevadas).

* Tejados: los tres primeros, con la regla actual de un solo tamaño por
  edificio. El de 2382 mm rara vez se monta en vivienda; se mantiene porque en
  naves agrícolas e industriales sí.
* Parcelas: `2382x1134` por defecto (`module=` ya es parámetro).
* Potencias: valores de referencia en el YAML con fecha; en código se sigue
  derivando `área × eficiencia` si no se da la potencia, como hoy.
* Test de regresión: los conteos de módulos de Alpicat cambian; documentar el
  cambio en CHANGELOG con la comparación antes/después (MWp por tamaño).

### 2.3 Sistemas en edificios (`RooftopSystem`, nuevo)

| Clave | Cubierta | Montaje | Inclinación | Separación de filas | Notas |
|---|---|---|---|---|---|
| `roof_coplanar_tile` | Inclinada, teja | Ganchos + perfil | La del faldón | Ninguna | Ventilación pobre (U térmica baja) |
| `roof_coplanar_sheet` | Inclinada, chapa/sándwich | Grapas directas | La del faldón | Ninguna | Industrial/agropecuario; más barato |
| `roof_flat_south` | Plana | Rack lastrado al Sur | 5–35° (ya existe) | Sin sombra en solsticio | Carga de lastre: comprobar kg/m² |
| `roof_flat_ew` | Plana | Rack lastrado Este-Oeste ("tienda") | 10–15° | Pasillo de mantenimiento cada N filas | **Nuevo:** la doc actual dice que no se costea |

`plan_pv_strings_in_buildings` ya genera los escenarios `coplanar`, `south_xx`
y `best`. Se añade `ew_10` / `ew_15` y se asocia cada escenario a un
`RooftopSystem` para costes y pérdidas. El tipo de cubierta (teja vs. chapa)
se toma del uso catastral si está (residencial → teja; industrial/agrario →
chapa); si no, `roof_coplanar_tile` por defecto.

### 2.4 Sistemas en parcelas (`MountingSystem`, ampliado)

Los 10 de `DEFAULT_SYSTEMS` se mantienen. Se añaden:

| Clave nueva | Tipo | Montaje | Altura libre | Por qué |
|---|---|---|---|---|
| `apv_overhead_st` | agrivoltaico | Elevado fijo como `apv_overhead`, módulo semitransparente | 4.5 m | Frutales y bayas: sustituye malla antigranizo, más luz que opaco |
| `apv_overhead_tracking` | agrivoltaico | Elevado con eje horizontal N-S, estrategia de prioridad agrícola (ver §7.4) | 4.5–5.5 m | Tipo del piloto IRTA en Mollerussa (paneles móviles sobre manzano) |
| `apv_overhead_low` | agrivoltaico | Elevado 2.5–3 m para cultivos permanentes bajos | 2.5–3 m | Categoría "colture permanenti" de las guías italianas (estructura 130–220 €/kW frente a 320–600 €/kW de la alta) |

Campos nuevos en `MountingSystem` (todos con defecto):

```python
module_tech: str = "topcon_mono"          # o "topcon_bifacial", "semi_transparent_30"
structure_cost_key: str = None            # clave en el catálogo de costes (§5)
thermal_u: tuple = (29.0, 0.0)            # (Uc, Uv) del modelo de Faiman/PVsyst
dc_ac_ratio: float = 1.25
inverter_class: str = "string_large"      # "string_small", "string_large", "central"
agri_priority_tracking: bool = False      # solo apv_overhead_tracking
```

### 2.5 Tabla de referencia que debe generarse automáticamente

Nueva función `describe_catalogue(catalogue) -> pandas.DataFrame` que produce
la "lista de tipos de fotovoltaica" con, por fila: ámbito (tejado / suelo /
agrivoltaica), sistema, tecnología de módulo, altura libre, GCR típico,
capex desglosado (bajo/central/alto), opex, pérdidas por defecto, cultivos
compatibles y marcos normativos que puede cumplir. Se escribe en
`docs/pv_catalogue_table.md` con un script de `helpers/`.

---

## 3. Modelo de pérdidas (`LossModel`, nuevo)

Sustituye `performance_ratio`. Energía AC en el punto de conexión:

```
E_ac = H_poa,eff · A_mod · η_STC
       · (1 − l_soiling) · f_IAM · f_temp · (1 − l_LID) · (1 − l_mismatch)
       · (1 − l_dc_cable) · η_inv · (1 − l_clip)
       · (1 − l_ac_cable) · (1 − l_trafo) · (1 − l_mv_line)
       · availability
```

`H_poa,eff` es el POA anual que ya da la base (incluye ganancia bifacial y
factores de sombra entre filas cuando procede).

| Pérdida | Tipo | Defecto central (rango) | Cómo se obtiene |
|---|---|---|---|
| Suciedad `l_soiling` | constante | 2 % (1.5–3 %) | Parámetro; algo más alto en parcela agrícola con polvo de laboreo (3 %) |
| IAM `f_IAM` | por sitio y montaje | ~0.97 | pvlib `iam.physical` sobre la serie horaria del píxel de referencia |
| Temperatura `f_temp` | por sitio y montaje | ~0.93–0.96 en Lleida | pvlib `temperature.faiman`/`pvsyst_cell` con `t2m`, viento ERA5-Land, U por montaje; `f_temp = Σ G_t·(1+γ(Tc−25)) / Σ G_t` |
| LID/LeTID `l_LID` | constante | 1 % (0.5–1.5 %) | Por tecnología |
| Dispersión `l_mismatch` | constante | 1 % (0.5–2 %) | +0.5 % en bifacial por irradiancia trasera no uniforme |
| Cable DC `l_dc_cable` | calculado | objetivo ≤1.5 % a STC | §3.1 |
| Inversor `η_inv` | por clase | 0.975 pequeño, 0.983 string grande, 0.985 central | Eficiencia europea; parámetro |
| Recorte `l_clip` | por sitio y montaje | 0–2 % con DC/AC 1.25 | pvlib: `Σ max(0, P_dc,t − P_ac,nom) / Σ P_dc,t` en el píxel de referencia |
| Cable AC BT `l_ac_cable` | calculado | ≤1 % | §3.1 |
| Transformador `l_trafo` | solo conexión en MT | 1–1.5 % | Pérdidas en carga + vacío (vacío 24 h/día, aunque no haya sol) |
| Línea MT `l_mv_line` | calculado | 0.1–0.5 % | §3.1, depende de la distancia (§6) |
| Disponibilidad | constante | 99 % fijo, 98.5 % seguidores | Parámetro |
| Degradación anual | ya existe | 0.4 %/año TOPCon (0.5 % hoy) | En `Economics` |

Aceptación: con los defectos, el PR equivalente de un campo fijo Sur 30° en
Alpicat debe salir entre 0.78 y 0.85 (hoy se supone 0.80) y el de cubierta
coplanar residencial entre 0.75 y 0.83.

### 3.1 Cables y pérdidas I²R

`cable_loss(power_w, length_m, voltage_v, section_mm2, material, phases)`:

* Resistencia `R = ρ(T) · L / S`, con ρ_Cu = 0.0225 Ω·mm²/m y
  ρ_Al = 0.036 Ω·mm²/m a 70–90 °C.
* DC: ida y vuelta, `ΔP/P = 2·R·I / V`; corriente de string del módulo (Imp).
* AC trifásico: `ΔP/P = R·P / (V² · cos²φ)`.
* **Pérdida anual ≠ pérdida a STC.** Como I²R crece con el cuadrado de la
  potencia, la pérdida energética anual es `l_STC · Σ P_t² / (P_STC · Σ P_t)`,
  que en la península sale ~0.5–0.6 × la de STC. Calcular ese factor con la
  misma serie horaria del píxel de referencia.
* Dimensionado: elegir la sección comercial mínima que cumple a la vez la
  caída de tensión objetivo (DC 1.5 %, AC BT 1.5 % hasta CGP, ITC-BT-40 para
  generación) y la intensidad admisible; devolver sección, coste y pérdida.

Longitudes:

* **Tejado:** DC = recorrido serpentina de cada string (ya está ordenado en
  serpentina) + bajante hasta el inversor, que se sitúa por defecto en el
  centroide del edificio a nivel de suelo (`inverter_location` parametrizable).
  AC = 10 m por defecto hasta el cuadro general.
* **Parcela:** inversores string distribuidos cada `inverter_block_kw`
  (p. ej. 250 kW); DC = media de distancia mesa → inversor; AC BT =
  distancia de cada inversor al centro de transformación (CT) de planta,
  ubicado en el punto del perímetro más cercano al punto de conexión (§6).

---

## 4. Cálculo por sitio con pvlib (`site_factors.py`, nuevo)

```python
factors = gs.compute_site_loss_factors(
    weather_df,               # ERA5-Land horario: ghi, dni, dhi, t2m, u10, v10
    latitude_deg, longitude_deg,
    systems=...,              # cada montaje/orientación de referencia
    modules=..., losses=LossModel())
# -> DataFrame por (system_key, orientation): f_IAM, f_temp, l_clip,
#    dc_i2r_ratio, ac_i2r_ratio, cell_temp_p95
```

* Orientaciones de referencia: las que aparecen en los escenarios (coplanar
  agrupado por clases de 10° de inclinación y 45° de azimut; racks;
  seguidores; vertical E/O y N/S).
* Añadir `t2m`, `u10`, `v10` a la descarga de ERA5-Land (`weather.py`); si no
  están, caer a un `f_temp` constante de 0.95 con aviso.
* Cachear en `<output_dir>/site_loss_factors.csv`.

---

## 5. Modelo de costes (`CostCatalogue`, nuevo)

### 5.1 Partidas

Capex = módulos + inversores + estructura + BOS eléctrico DC/AC + obra civil e
instalación + vallado + ingeniería, permisos y gestión + monitorización
agronómica (solo agrivoltaica) + conexión a red (§6).

Cada partida se expresa en su unidad natural (€/Wp, €/W_ac, €/m, €/m²,
€/ud, € fijo, % del resto) y se agrega por escenario. Se guarda el desglose en
columnas `capex_modules_eur`, `capex_inverter_eur`, `capex_structure_eur`,
`capex_bos_eur`, `capex_civil_eur`, `capex_fence_eur`, `capex_soft_eur`,
`capex_monitoring_eur`, `capex_grid_eur`.

### 5.2 Valores iniciales (España, 2026, sin IVA)

**Fuentes verificadas** marcadas con [f]; el resto son **estimaciones de
partida** para calibrar con presupuestos reales.

| Partida | Unidad | Bajo | Central | Alto | Nota |
|---|---|---|---|---|---|
| Módulo TOPCon bifacial (mayorista) | €/Wp | 0.11 | 0.12 | 0.14 | [f] sun.store oct-2026: 0.116 |
| Módulo TOPCon monofacial | €/Wp | 0.12 | 0.13 | 0.15 | [f] 0.131 |
| Módulo full black (residencial) | €/Wp | 0.13 | 0.145 | 0.17 | [f] 0.144 |
| Módulo semitransparente agrivoltaico | €/Wp | 0.25 | 0.35 | 0.50 | Estimación; producto de nicho |
| Margen distribución/instalador sobre módulo | % | 10 | 20 | 35 | Más alto cuanto más pequeña la instalación |
| Inversor híbrido pequeño | €/W_ac | 0.09 | 0.10 | 0.13 | [f] 103 €/kW |
| Inversor string pequeño | €/W_ac | 0.05 | 0.055 | 0.07 | [f] 54 €/kW |
| Inversor string grande | €/W_ac | 0.022 | 0.025 | 0.04 | [f] 24 €/kW mayorista |
| Estructura coplanar teja / chapa | €/Wp | 0.05 / 0.03 | 0.07 / 0.04 | 0.10 / 0.06 | Estimación |
| Rack lastrado plano Sur / Este-Oeste | €/Wp | 0.06 / 0.05 | 0.08 / 0.06 | 0.11 / 0.08 | Estimación; + lastre |
| Estructura suelo fija | €/Wp | 0.05 | 0.065 | 0.08 | [f] guías IT: 65 €/kW |
| Seguidor 1 eje | €/Wp | 0.09 | 0.11 | 0.14 | Estimación (~+12 % capex total, coherente con `DEFAULT_SYSTEMS`) |
| Seguidor 2 ejes | €/Wp | 0.20 | 0.25 | 0.32 | Estimación |
| Pastoreo (fija elevada 1.2 m) | €/Wp | 0.07 | 0.08 | 0.10 | Estimación |
| Elevada baja 2.5–3 m (permanentes) | €/Wp | 0.13 | 0.175 | 0.22 | [f] guías IT/Fraunhofer: 130–220 €/kW |
| Elevada alta 4–6 m (herbáceos) | €/Wp | 0.32 | 0.45 | 0.60 | [f] guías IT/Fraunhofer: 320–600 €/kW |
| Elevada con seguimiento | €/Wp | 0.40 | 0.55 | 0.75 | Estimación |
| Vertical bifacial | €/Wp | 0.10 | 0.13 | 0.16 | Estimación |
| BOS eléctrico (cable, cajas, protecciones) tejado / suelo | €/Wp | 0.06 / 0.03 | 0.08 / 0.04 | 0.12 / 0.06 | Estimación; se sustituye por el cálculo de §3.1 cuando haya longitudes |
| Preparación e instalación suelo / elevada | €/Wp | 0.10 / 0.20 | 0.15 / 0.30 | 0.18 / 0.35 | [f] guías IT: 150 vs 300 €/kW |
| Mano de obra tejado residencial / C&I | €/Wp | 0.15 / 0.07 | 0.22 / 0.10 | 0.30 / 0.15 | Estimación |
| Vallado perimetral | €/m | 12 | 18 | 25 | Estimación |
| Ingeniería, legalización, dirección de obra | € fijo + % | 800 € + 3 % | 1,500 € + 5 % | 3,000 € + 8 % | Estimación; en suelo >1 MW añadir tramitación ambiental fija |
| Garantía de acceso | €/kW | — | 40 | — | Coste financiero, se devuelve; verificar exenciones (≤100 kW) |
| Monitorización agronómica: informe asseverado | €/informe + €/ha | 100 + 20 | 200 + 35 | 300 + 50 | [f] guías IT §4.2.2 (periodicidad anual o trienal, parámetro) |
| Estación microclima (T, HR, viento, radiación) | € | — | 7,000 | — | [f] guías IT §4.2.3 (2.5 + 2.5 + 2 k€) |
| O&M tejado / suelo / seguidor / agrivoltaica | €/kWp·año | 10 / 8 / 12 / — | 15 / 11 / 14 / suelo × 0.87 | 20 / 14 / 18 / — | [f] guías IT: O&M agrivoltaica −13 % vs suelo (sin desbroce) |
| Reposición de inversor (año 12–15) | % coste inicial | 50 | 70 | 100 | Estimación |
| Seguro | % capex/año | 0.25 | 0.35 | 0.5 | Estimación |

Pruebas de cordura de capex total (sin conexión), a cumplir con los valores
centrales, como tests:

| Caso | Rango esperado (€/Wp) |
|---|---|
| Residencial coplanar 5 kWp | 0.9–1.5 |
| C&I cubierta chapa 100 kWp | 0.50–0.80 |
| Suelo fijo 5 MWp | 0.38–0.55 |
| Agrivoltaica elevada herbáceos 1 MWp | 0.85–1.30 |
| Agrivoltaica elevada permanentes 1 MWp | 0.65–1.0 |

La razón entre elevada herbáceos, elevada permanentes y suelo fijo debe
parecerse a la de las guías italianas (≈ 1.6 : 1.25 : 1 sobre suelo fijo).

### 5.3 Economías de escala

`soft_costs` y `labour` llevan un factor `(P / P_ref)^(−b)` con `b` ≈ 0.1–0.15
y suelo/techo, para que una instalación de 3 kWp no salga al precio por Wp de
una de 1 MWp. Parámetros en el catálogo.

---

## 6. Conexión a red (`grid_connection.py`, nuevo)

### 6.1 Árbol de decisión por potencia AC

| Rango (AC) | Nivel | Qué se costea | Valor de la energía |
|---|---|---|---|
| ≤ 15 kW, autoconsumo en suelo urbanizado | BT interior | Nada adicional (exento de permisos de acceso y conexión) | Autoconsumida a precio de término de energía; excedente con compensación simplificada |
| ≤ 100 kW | BT | Acometida BT: zanja + cable desde la parcela/edificio hasta la red BT o el CT de distribución más cercano, CGP, contador | Autoconsumo + compensación simplificada (≤100 kW); o venta si es solo generación |
| 100 kW – `mv_max_kw` (~5–10 MW según línea) | MT (25 kV típico en Lleida) | CT elevador de planta + línea MT hasta el punto de conexión + celdas/maniobra/telemando en el punto | Venta a mercado (precio de captura) o PPA |
| > `mv_max_kw` | AT | No se modela: marcar `grid_level="HV_out_of_scope"` y no seleccionar salvo que se pase un coste a medida | — |

Valores (parámetros del catálogo; estimaciones a calibrar con presupuestos de
la distribuidora):

| Elemento | Unidad | Bajo | Central | Alto |
|---|---|---|---|---|
| Cable BT Al 3×240+150 en zanja | €/m | 40 | 60 | 90 |
| Acometida BT fija (CGP, contador, derechos) | € | 1,000 | 2,500 | 5,000 |
| CT elevador prefabricado 630–1,000 kVA | € | 50,000 | 70,000 | 100,000 |
| CT por cada MVA adicional | €/MVA | 20,000 | 30,000 | 45,000 |
| Línea MT aérea 25 kV | €/km | 35,000 | 50,000 | 70,000 |
| Línea MT subterránea 25 kV | €/km | 80,000 | 110,000 | 150,000 |
| Punto de conexión MT (celdas, telemando, supervisión) | € | 20,000 | 40,000 | 60,000 |

Los umbrales del árbol (15 kW, 100 kW, `mv_max_kw`) y los costes son
**por país** en el YAML (`grid.ES`, `grid.IT`, `grid.PT`, `grid.GR`). Los de
Italia, Portugal y Grecia se dejan vacíos hasta verificarlos con los socios
del piloto; mientras falten, el árbol usa los españoles y marca
`grid_rules_assumed=True`.

### 6.2 Datos de red: módulo `grid_data.py` (nuevo)

Objetivo: una capa unificada `grid_nodes` (puntos) y `grid_lines` (líneas) por
región, con este esquema mínimo, sea cual sea la fuente:

| Campo | Tipo | Nota |
|---|---|---|
| `node_id` | str | Estable: id de la distribuidora si existe; si no, `osm:<tipo>/<id>` |
| `kind` | str | `transmission_substation`, `primary_substation` (AT/MT), `secondary_substation` (CT MT/BT), `mv_line_tap` |
| `voltage_kv` | float | Un registro por nivel de tensión (una subestación 66/25 kV da dos filas) |
| `available_mw`, `occupied_mw`, `admitted_pending_mw` | float | Vacío si no se conoce |
| `free_positions` | int | Posiciones libres en la subestación |
| `zero_node` | bool | Nudo sin capacidad ("nudo 0") |
| `capacity_source`, `capacity_date` | str, date | Trazabilidad; las capacidades caducan cada mes o trimestre |
| `osm_id`, `dso_id`, `match_distance_m`, `match_score` | — | Resultado del cruce OSM ↔ distribuidora |
| `geometry` | Point / LineString | CRS de la región |

#### 6.2.1 Topología: OpenStreetMap

**Método: el mismo que usa hypercadaster_ES para los puntos de interés**
(`hypercadaster_ES/downloaders.py::download_osm_pbf` y
`hypercadaster_ES/utils.py::load_subregion_pois`): extracto `.osm.pbf` de
Geofabrik por región, descargado una vez y leído en local con pyrosm, no
consultas a Overpass. Allí se cambió por eso mismo: una provincia disparaba
miles de peticiones a Overpass y tardaba horas.

`load_subregion_power(subregion_slug, pbf_path, cache_dir, crs_out)`:

1. **Descarga.** Reutilizar `hypercadaster_ES.downloaders.download_osm_pbf`
   (caché en `<osm_dir>/pbf/`, reintentos, fichero `.part`) y, en España,
   `hypercadaster_ES.utils.cadaster_code_to_geofabrik_subregion` para elegir
   el extracto de la comunidad autónoma (Cataluña: `europe/spain/cataluna`).
   greenshadow ya importa de hypercadaster_ES el tiempo (`weather.py`), así que
   se sigue el mismo patrón: import perezoso y `ImportError` con instrucciones
   si falta. No copiar el código.
2. **Fuera de España**, hypercadaster no tiene tabla: añadir en greenshadow
   `GEOFABRIK_SUBREGIONS = {"FVG": "europe/italy/nord-est", "ALT":
   "europe/portugal", "CRE": "europe/greece"}` (Creta no tiene extracto propio;
   se recorta el de Grecia). Comprobar cada slug antes de fijarlo, como se hizo
   con los españoles: deben devolver `application/octet-stream`, no una página
   404 en HTML.
3. **Lectura de una pasada** con pyrosm:
   `OSM(pbf_path).get_data_by_custom_criteria(custom_filter={"power": [...]},
   osm_keys_to_keep="power", filter_type="keep", keep_nodes=True,
   keep_ways=True, keep_relations=True)`. `get_pois` (lo que usa
   hypercadaster) sirve para puntos y polígonos, pero las líneas son vías
   abiertas y hay que pedirlas con el filtro genérico.
4. **Etiquetas.** Como en hypercadaster, expandir del JSON `tags` las columnas
   que pyrosm no saca: `voltage`, `substation`, `transformer`, `operator`,
   `ref`, `name`, `cables`, `frequency`, `location`, `line`,
   `plant:source`, `generator:source`, `plant:output:electricity`.
5. **Caché** del resultado en GeoParquet por región
   (`<osm_dir>/pbf_power/<subregion>.parquet`) y en memoria, y recorte al
   municipio con su extensión más un margen (`buffer_m`, 2 km por defecto: una
   parcela puede conectarse a una subestación del municipio vecino).
6. **Comprobar en un test** que las subestaciones mapeadas como vías cerradas
   salen como polígono (si pyrosm las devuelve como línea, cerrarlas) y que las
   líneas salen como `LineString`.

Elementos a leer:

* `power=substation` (con `substation=transmission|distribution|minor_distribution`),
  `power=line`, `power=cable`, `power=minor_line`, `power=transformer`,
  `power=pole` con `transformer=*`, y `power=plant|generator` con
  `plant:source=solar` (instalaciones existentes, para excluir parcelas y
  tejados ya ocupados y para el contexto de saturación).
* Tensión: `voltage` puede ser múltiple (`"220000;66000"`); partir y
  clasificar AT (> 36 kV), MT (1–36 kV), BT. Las líneas sin `voltage` se
  clasifican por `power=minor_line` (MT/BT) o se dejan `unknown`.
* Las subestaciones vienen como polígono: usar el centroide como nudo y
  guardar el polígono.
* **Calidad.** OSM es casi completo en AT y subestaciones, y muy irregular en
  MT y en CT. El módulo calcula y guarda indicadores por municipio: km de
  línea MT por km², proporción de líneas con `voltage`, nº de CT. Si la
  cobertura MT de un municipio está por debajo de un umbral, la conexión en MT
  se calcula contra la subestación (no contra la línea) y se marca
  `mv_topology_incomplete=True`.
* Licencia ODbL: atribución en las salidas.
* Además de la caché por región, la capa recortada se escribe en `<output_dir>/grid/osm_power.gpkg` con la fecha del extracto de Geofabrik.

#### 6.2.2 Capacidad: España

* **Ficheros de las distribuidoras (fuente oficial).** Desde la resolución de
  la CNMC de 30-04-2025 (BOE 19-05-2025) todas las distribuidoras publican la
  capacidad de acceso en XLS y CSV con nombres de fichero y columnas
  normalizados. Basta **un único lector** para todas.
  * e-distribución (código R1-299; Cataluña es suya en su mayor parte)
    publica mensualmente en su página de capacidad de generación; ficheros
    `AAAA_MM_DD_R1299_generación.csv`.
  * Formato observado (noviembre 2026): separador `;`, decimales con coma,
    21 columnas: *Gestor de red, Provincia, Municipio, Coordenada UTM X,
    Coordenada UTM Y, Subestación, Nivel de Tensión (kV), Capacidad disponible
    (MW), Capacidad comprometida por cuestiones regulatorias, Capacidad ocupada
    (MW), Capacidad admitida y no resuelta (MW), Posiciones ocupadas,
    Posiciones libres, Nudo Afección RdT, Nudo limitado por Scc, Nudo 0\*,
    Comentarios, Comunidad Autónoma, Nombre Subestación*, y de nuevo
    *Provincia* y *Municipio* (columnas duplicadas: leer por posición, no por
    nombre).
  * **Huso UTM no declarado.** El fichero da X/Y sin huso ni datum. Inferirlo
    por fila: probar ETRS89 husos 28–31 y quedarse con el que cae dentro del
    municipio declarado (límites municipales de hypercadaster/INE); si ninguno
    cae, marcar `coord_suspect=True`.
  * Una fila por subestación y nivel de tensión: son nudos de más de 1 kV
    (barras de subestaciones AT/AT y AT/MT), **no** CT de MT/BT.
  * Lista de distribuidoras y URLs en el YAML; para Cataluña, además de
    e-distribución, las pequeñas distribuidoras locales que publiquen en el
    mismo formato.
  * La descarga desde el servidor puede requerir navegador (el entorno de
    desarrollo de Claude no pudo descargarla directamente): soportar
    `local_file=` además de URL.
* **Mapa de la CNMC (ArcGIS Experience `0dac803d644f41519fdd11da11ef10ae`).**
  Es una vista nacional (transporte y distribución, generación y demanda,
  actualización mensual) construida con los mismos datos, y la CNMC advierte
  que no es vinculante. Uso propuesto: comprobación cruzada y distribuidoras
  cuyo CSV no se lee. Extracción:
  1. `https://www.arcgis.com/sharing/rest/content/items/<id>/data?f=json`
     devuelve la configuración de la aplicación con sus `dataSources`
     (ids de mapas web o URLs de `FeatureServer`/`MapServer`).
  2. Para cada mapa web, `.../items/<webmap_id>/data?f=json` →
     `operationalLayers[].url`.
  3. Para cada capa, `<url>/query?where=1=1&outFields=*&f=geojson` paginando
     con `resultOffset`/`resultRecordCount` hasta agotar
     (`exceededTransferLimit=false`).
  4. Si alguna capa no es pública, la API devuelve error de token: entonces no
     se puede extraer sin permiso y se queda en los CSV.
  Antes de programarlo, comprobarlo a mano en el navegador (pestaña Red de las
  herramientas de desarrollo: aparecen las llamadas a `FeatureServer`) y
  revisar las condiciones de uso. No se pudo verificar desde aquí si las capas
  son públicas.
* Mapas de demanda: mismo lector, columna de capacidad de demanda; útil para
  autoconsumo con carga (bombeo, cámaras).

#### 6.2.3 Capacidad: los otros pilotos

| Piloto | Topología | Capacidad | Estado y acción |
|---|---|---|---|
| **Alto Alentejo (PT)** | OSM + E-REDES | Portal de datos abiertos de E-REDES, dataset `capacidade-rececao-rnd`: subestaciones AT/MT, **área de influencia de las líneas de MT** y capacidad de recepción con previsión; JSON/CSV, trimestral, CC BY 4.0 | El mejor caso: API Opendatasoft (`/api/explore/v2.1/catalog/datasets/capacidade-rececao-rnd/exports/geojson`). Las áreas de influencia permiten asignar parcelas a subestación sin Voronoi |
| **Friuli-Venezia Giulia (IT)** | OSM + Terna (D3.2 cita Terna/EagleFVG para topología y congestión) | No hay un formato nacional por nudo equivalente al español. Candidatos: el mapa del GSE de áreas de **cabine primarie** (publicado para comunidades energéticas: da polígonos de servicio de cada subestación AT/MT), el visor Econnextion de Terna (solicitudes de conexión, saturación) y la información de e-distribuzione | Pedir a APEFVG la vía de acceso. Usar los polígonos de cabine primarie como zonas de asignación; capacidad desconocida hasta tenerla (`available_mw=NaN`) |
| **Creta (GR)** | OSM | HEDNO solo publica PDFs por región continental con datos antiguos; para Creta e islas solo avisos de red saturada, no capacidad por subestación | Capacidad no disponible en abierto: pedir a HMU/HEDNO. Mientras, topología OSM y bandera `grid_capacity_unknown=True`; el escenario se valora sin límite de capacidad pero se avisa |
| **Cataluña (ES)** | OSM | CSV normalizados (§6.2.2) + CNMC | Implementar primero |

Cada piloto tiene un `GridDataAdapter` en `pipelines/` (como ya se hace con
catastro y parcelas), que devuelve `grid_nodes` y `grid_lines` con el esquema
común.

#### 6.2.4 Cruce OSM ↔ distribuidora

`match_capacity_to_osm(capacity_nodes, osm_substations)`: candidatos a menos
de 1 km (parámetro), puntuación combinada de distancia, similitud del nombre
(normalizado, sin "SET", "ST", "SE") y compatibilidad de tensiones;
asignación uno a uno por algoritmo húngaro. Sin pareja: el nudo de la
distribuidora se conserva con sus coordenadas. Informe de cruce en
`grid/capacity_match_report.csv`.

### 6.3 Vincular edificios y parcelas a un nudo

`assign_connection_nodes(sites, grid_nodes, grid_lines, method=...)`, donde
`sites` son edificios o parcelas con su potencia AC por escenario.

| Método | Qué hace | Cuándo |
|---|---|---|
| `"nearest"` | Nudo más cercano del nivel de tensión que toca (BT → CT; MT → línea MT o subestación AT/MT) | Rápido, para exploración |
| `"voronoi"` | Celdas de Voronoi de los nudos AT/MT, recortadas a la región; cada sitio hereda la subestación de su celda | Visualización y respaldo cuando no hay topología MT |
| `"service_area"` | Polígonos oficiales de servicio (áreas de influencia de E-REDES, cabine primarie del GSE) | Donde existan: sustituyen al Voronoi |
| `"feeder"` | Punto más cercano de la línea MT de OSM y se sigue el grafo de líneas hasta su subestación | Donde la MT de OSM es suficientemente completa |
| `"least_cost"` (**por defecto**) | Para cada sitio y escenario, candidatos dentro de un radio por nivel (BT 500 m, MT 15 km); coste = conexión (§6.1, con la longitud real o euclídea × `routing_factor`) + penalización si la capacidad no alcanza; elige el mínimo factible | Cálculo de VAN |

Por qué no basta el más cercano ni el Voronoi: ignoran la capacidad y la
topología de los alimentadores, y un nudo cercano saturado ("nudo 0") no sirve
aunque esté al lado.

**Capacidad compartida.** Las distribuidoras advierten que la capacidad
publicada no es acumulable ni simultánea, y que conectar un generador reduce la
de los nudos vecinos. Para no asignar diez parcelas de 4 MW a un nudo de 5 MW:

1. Ordenar los sitios por el criterio de selección (VAN descendente).
2. Asignar de uno en uno descontando su potencia del nudo; si no cabe, pasar
   al siguiente nudo factible más barato o marcar `grid_capacity_exceeded`.
3. Guardar dos resultados: `capacity_mode="independent"` (cada sitio ve la
   capacidad completa, como hoy cualquier mapa) y `"sequential"` (lo anterior).
   El segundo es el que responde a "¿cuánto cabe de verdad en este municipio?".

Las capacidades se tratan como orientativas: nunca se presenta un sitio como
"conectable", solo como "con capacidad publicada a fecha X".

### 6.4 Agregación de parcelas (fase opcional)

Varias parcelas contiguas del mismo titular o polígono comparten CT y línea.
`cluster_parcels_for_connection(parcels, max_gap_m, max_kw)` y reparto del
coste de conexión por potencia. Sin esto, las parcelas pequeñas en MT nunca
salen rentables, lo cual es cierto aislado pero no agregado.

---

## 7. Modelo agronómico y regla del 40 %

### 7.1 Definición precisa de la restricción

Rendimiento agrícola relativo de la parcela (toda `S_tot`, no solo la zona con
paneles):

```
R = Producción_con_FV / Producción_base
  = [ (S_tot − S_build) · y_open + S_build · f_crop · y_rel ] / (S_tot · y_open)
```

* `y_rel` = rendimiento relativo bajo el sistema (respuesta a la sombra, §7.3).
* `f_crop` = fracción cultivable del área construida (postes, pasillos,
  búferes de maquinaria).
* **Restricción del usuario:** `R_pesimista ≥ 0.60` (pérdida máxima 40 %).
  Coincide con el criterio catalán (rendimiento total ≥ 60 % del original).
* **El cultivo es siempre el declarado** (decisión rev. 2). En las parcelas
  sin filas detectadas, el escenario agrivoltaico se evalúa con el
  `CropProfile` que corresponde al cultivo declarado, no con todos los del
  catálogo como hoy (hoy `_scenarios` cruza cada sistema con cada cultivo). Es
  un cambio de comportamiento: se controla con `crop_assignment="declared"`
  (defecto nuevo) frente a `"catalogue"` (comportamiento actual, para
  exploración).
* Queda previsto, sin implementar, `allow_crop_change=True`: entonces `R` se
  mediría en valor (€/ha de producción estándar) y se exigiría mantener o
  mejorar la orientación productiva (guías IT, requisito B.1.b).
* Uso declarado sin `CropProfile` (o sin dato de cultivo): se evalúa con
  `DEFAULT_SHADE_RESPONSE` en su variante pesimista y se marca
  `crop_profile_fallback=True`.

Columnas nuevas: `relative_agri_production` (central),
`relative_agri_production_low` (pesimista), `agri_loss_limit_ok`.

### 7.2 Luz que llega al cultivo (sustituye `_crop_effect`)

Hoy: reducción = cobertura (elevado) o 0.5 × cobertura (entre filas). Es
grosero y no distingue estación ni transmitancia. Propuesta:
`ground_light_profile(cross, pitch, direction, sun_table, diffuse_share, tau,
calendar)` con un **trazado 2D en la sección transversal** (las filas son
periódicas y largas):

1. Para cada posición solar *t* de la tabla solar (ya existe), proyectar la
   sección del panel (o del seguidor en su ángulo a esa hora, o del panel
   vertical) sobre el suelo y obtener la fracción sombreada de cada franja de
   suelo (discretizar el pitch en ~50 franjas). Sombra parcial = `1 − τ`.
2. Difusa: factor de visión de cielo de cada franja en la geometría 2D
   periódica (cuerdas cruzadas de Hottel), con la misma `τ`.
3. Ponderar por el **calendario de cultivo**: solo cuentan las horas del
   periodo vegetativo (cereal de invierno nov–jun, maíz may–sep, alfalfa
   mar–oct, frutales abr–oct, viña abr–sep, olivo todo el año). Con el sol bajo
   del invierno, el cereal pierde más luz de la que da la cobertura media.
4. Salida: reducción media de PAR en la franja cultivada, percentil 10 de la
   franja peor (para homogeneidad) y área cultivable.

Validación: comparar con la fórmula actual en el límite (sin `τ`, todo el
año) y con el modelo de suelo de `pvlib.bifacial` (`infinite_sheds` y sus utilidades de fracción de suelo sombreado).
Para pastoreo y elevado, la media sobre el pitch debe tender a la cobertura;
para filas bajas, a ~0.5 × cobertura en verano.

### 7.3 Respuesta del cultivo a la sombra

Se mantiene la forma lineal a trozos (Laub et al. 2022): sin pérdida hasta el
umbral, pendiente después. Catálogo `crops.yaml` (no ligado a Lleida ni a
SIGPAC: ver §7.7), cada cultivo con `(umbral, pendiente)` en **tres
variantes** (optimista, central, pesimista), calendario por región, margen
bruto €/ha por región, anchos de maquinaria y códigos HCAT asociados. Primera
tanda, cultivos de Lleida:

| Cultivo | Uso SIGPAC | Grupo de tolerancia | Umbral / pendiente central | Pitch por maquinaria |
|---|---|---|---|---|
| Trigo/cebada secano | TA | Poco tolerante | 0.10 / 0.9 | 10–12 m (cosechadora) |
| Maíz regadío | TA | No apto (C4, mucha luz) | 0.05 / 1.0 | 10–12 m |
| Alfalfa | TA | Tolerancia media | 0.15 / 0.6 | 8–10 m |
| Hortícolas de hoja | TH | Tolerante | 0.25 / 0.5 | 6–8 m |
| Manzano/peral | FY | Tolerante, elevado | 0.30 / 0.4 | Sobre fila (rows_overhead) |
| Melocotonero/nectarina | FY | Tolerancia media (calibre y color) | 0.20 / 0.5 | Sobre fila |
| Almendro | FS | Poco tolerante | 0.15 / 0.6 | Calles 6–7 m |
| Olivo | OV | Media | 0.20 / 0.5 | Calles |
| Viña | VI | Tolerante | 0.25 / 0.4 | 7.5–9 m |
| Bayas | — | Muy tolerante | 0.30 / 0.4 | Elevado 5–7 m |
| Pastos/ovino | PS, PR, PA | Tolerante | 0.30 / 0.3 | Bajo campo |

Segunda tanda, cultivos dominantes de los otros pilotos (según D3.2):

| Cultivo | Piloto | Nota |
|---|---|---|
| Soja | FVG | Leguminosa C3; tolerancia media, umbral / pendiente de partida 0.15 / 0.6 |
| Maíz, cereal de invierno, viña | FVG | Reutilizan los perfiles de Lleida con calendario propio |
| Olivo | Creta, Alto Alentejo | En Creta es casi todo el cultivo leñoso (~143.000 de ~147.000 ha en 2016) |
| Hortícola en invernadero | Creta | No es "sombra sobre cultivo al aire libre": FV en la cubierta del invernadero, con transmitancia de la cubierta; perfil y sistema propios (fase posterior) |
| Pasto y dehesa/montado con ganado | Creta, Alto Alentejo | Perfil de pastoreo; en montado, el arbolado ya sombrea (usar la base con vegetación) |

Estos números son puntos de partida; las variantes optimista/pesimista son
±0.05 en umbral y ±30 % en pendiente hasta calibrar. Cualquier cultivo sin
dato propio usa `DEFAULT_SHADE_RESPONSE` en su variante pesimista.

Mejora opcional de calidad (fase posterior): penalización de calidad
comercial en fruta (color, calibre) como factor de precio, no de toneladas.

### 7.4 Seguimiento con prioridad agrícola

Para `apv_overhead_tracking`: en las horas del calendario en que el cultivo
está por debajo de su umbral de saturación lumínica, el seguidor sigue al sol
(prioridad energía); por encima del umbral de reducción admisible, gira para
dejar pasar luz (paneles de canto al sol). Implementar como una política que,
dada la tabla solar, decide el ángulo por hora con un objetivo: maximizar
energía sujeto a `reducción_PAR_estacional ≤ r_obj`, donde `r_obj` se elige
para que `R_pesimista ≥ 0.60`. Resolver por bisección sobre la fracción de
horas en modo "agrícola".

### 7.5 Marcos normativos como banderas de cumplimiento

Función `compliance_flags(record, frameworks=("user_40", "cat_2024",
"it_2022", "din_91434"))`, cada uno con sus umbrales en el YAML:

| Marco | Condiciones (a codificar; verificar textos vigentes) |
|---|---|
| `user_40` | `R_pesimista ≥ 0.60` |
| `cat_2024` (instrucción técnica catalana) | Rendimiento total ≥ 60 %; tierra perdida por estructuras, viales y franjas ≤ 15 % o 20 % según soporte alto o bajo; sin hormigonado salvo CT |
| `it_2022` (guías MITE/GSE/ENEA/CREA/RSE) | `S_agri ≥ 0.7·S_tot`; `LAOR ≤ 40 %`; `FV_agri ≥ 0.6·FV_standard` (FV_standard: fijo Sur, latitud − 10°, η = 20 %); altura ≥ 2.1 m (cultivo) o ≥ 1.3 m (ganadería) para "avanzado" (requisito C) |
| `din_91434` (Alemania) | Pérdida de superficie ≤ 10 % (cat. I) / ≤ 15 % (cat. II); rendimiento ≥ 66 % |

`LAOR = S_pv / S_tot` y `FV_standard` se calculan siempre y se guardan, porque
son los indicadores comparables entre marcos. La elegibilidad PAC en España
(modificación del RD 1048/2022, BOE 15-10-2025) considera elegible toda la
superficie de cultivo con agrivoltaica, con requisitos pendientes de
desarrollo: guardar un campo `cap_eligible` que hoy sea igual a
`agri_loss_limit_ok` y se pueda redefinir.

### 7.6 Selección del escenario por parcela

```
feasible = {s : agri_loss_limit_ok(s) and land_loss_ok(s) and grid_ok(s)}
best_agrivoltaic = argmax_criterion(feasible)          # npv por defecto
best_pv_only     = argmax_criterion(pv_field scenarios) # referencia, no cumple
pareto           = frente no dominado (energía, R, VAN)
```

* Siempre se informa también del mejor campo FV puro, para que la decisión
  muestre cuánto VAN se sacrifica por mantener la actividad agrícola.
* `best_viable` se mantiene: VAN > 0 frente a dejar la parcela como está.
* Robustez: un escenario solo se declara ganador si lo es con los costes
  centrales **y** sigue siendo factible con la respuesta pesimista del cultivo.
  Se añade `win_rate` = fracción de 200 muestras Monte Carlo (costes, precio,
  respuesta) en que gana.
* Matriz que pide el usuario: `crop_system_matrix(scenarios_df)` →
  cultivo × sistema con `R` (pesimista), factible sí/no, VAN mediano y kWh/kWp.
  Se escribe en `parcel_pv_crop_system_matrix.csv` y como tabla en el informe.
  Como el cultivo es el declarado, la matriz es **informativa** (qué pasaría
  con cada cultivo en cada sistema en esta parcela tipo) y no entra en la
  selección.

### 7.7 Independizar el modelo de cultivos de SIGPAC

Hoy `plan_parcel_pv_scenarios`, `detect_crop_rows` y
`filter_agricultural_parcels` dependen de `uso_sigpac` y del identificador de
7 campos de SIGPAC (TODO.txt ya lo señala). Para los otros pilotos:

1. **Esquema interno de parcela** (alineado con fiboa): `parcel_id`,
   `geometry`, `year`, `hcat_code` (HCAT de EuroCrops), `crop_group`
   (grupo interno de `crops.yaml`), `land_use_code` y `land_use_source`
   (código original y su sistema), `is_agricultural`, `is_permanent_crop`,
   `irrigated` (si se conoce).
2. **`CropSourceAdapter` por región** que lee la fuente y rellena ese
   esquema. Las tablas de correspondencia (código regional → HCAT → grupo
   interno) son CSV versionados en `greenshadow/data/crop_mappings/`.
   `SIGPAC_USE_MARGIN_EUR_HA`, `SIGPAC_USE_SHADE_RESPONSE` y
   `SIGPAC_SPACING_PRIORS` pasan a estar indexados por `crop_group`, con la
   tabla SIGPAC como una correspondencia más (compatibilidad hacia atrás).
3. **Fuentes por piloto:**

| Piloto | Fuente prevista (D3.2) | Alternativa abierta | Estado |
|---|---|---|---|
| Cataluña | SIGPAC / DUN | — | Ya implementado |
| Alto Alentejo | Parcelario IFAP | Parcelas de Portugal en formato fiboa con códigos HCAT (ediciones 2017–2025, GeoParquet en source.coop, accesible con DuckDB sin credenciales); EuroCrops v2 | Viable ya. Ojo: en ediciones antiguas falta el cultivo en el 19–33 % de las parcelas (solo cubierta del suelo); usar la edición más reciente. En el D3.2 el cultivo no es relevante para el caso de cubiertas (UC-ALT-02) |
| FVG | AGEA/SIAN | EuroCrops v2 en Italia parece cubrir solo la región ITI1 (Toscana), no FVG; mapa de cultivos de la UE del JRC (EUCROPMAP, 10 m) como último recurso | Pedir a APEFVG acceso a las declaraciones (AGEA/SIAN o servicio regional); verificar la cobertura de EuroCrops |
| Creta | OPEKEPE / ELSTAT | Grecia no está en EuroCrops; EUCROPMAP + detección de invernaderos por ortofoto/Sentinel-2 | Pedir a HMU el acceso a OPEKEPE; sin él, la parcela es catastral (Ktimatologio) y el cultivo es una clasificación, con su incertidumbre como bandera |

4. Cuando el cultivo venga de una clasificación (mapa raster) y no de una
   declaración, se asigna por mayoría de píxeles en la parcela y se guarda la
   pureza (`crop_purity`); por debajo de 0.6 se usa el perfil pesimista.
5. **Márgenes comparables entre regiones.** Calibrar `gross_margin` y el
   margen de base con la red contable agraria europea (FADN/RICA, que en
   España es la RECAN), por región NUTS2 y orientación técnico-económica,
   que es la misma fuente para los cuatro pilotos. Las guías italianas usan
   precisamente RICA para su análisis de productividad.

---

## 8. Economía

### 8.1 Parcelas

`Economics` gana: `inverter_replacement_year`, `insurance_frac`,
`decommissioning_eur_kwp` (año final, neto de reciclaje), `land_lease_eur_ha`
(escenario alternativo: el agricultor arrienda a un promotor, para comparar
con agrivoltaica propia), `price_profile` (`"capture"` o `"ppa"`), y
`grid_level`-dependiente: ≤100 kW puede ser autoconsumo de la explotación
(bombeo de riego, cámaras frigoríficas) si se aporta un perfil de consumo.

Autoconsumo agrícola opcional: `farm_load_profile` horario (p. ej. bombeo de
riego en verano) → fracción autoconsumida con la producción horaria del píxel
de referencia escalada; la energía autoconsumida se valora al término de
energía de la tarifa (`retail_price_eur_mwh`).

### 8.2 Tejados (nuevo: hoy no hay economía)

> **Decisión 2026-11-09:** en esta iteración, sin autoconsumo: solo capacidad,
> capex desglosado y LCOE. Lo que sigue (perfiles, autoconsumo,
> `size_to_load`, VAN) queda para después.

`value_rooftop_scenarios(summary_df, buildings, economics, load_profiles)`:

* Consumo anual por edificio desde uso y superficie catastral (hypercadaster)
  con perfiles horarios por uso (residencial, comercial, industrial; perfiles
  de consumo estándar o propios).
* Autoconsumo horario = min(producción, consumo); excedente compensado (≤100
  kW) o vendido.
* Escenario de dimensionado: además de "máxima capacidad" (lo que hay hoy),
  `size_to_load` (potencia que maximiza VAN dado el consumo), porque en tejado
  la mejor instalación casi nunca es llenar la cubierta.
* Salida por edificio y escenario: capex desglosado, autoconsumo %, VAN, TIR,
  retorno, LCOE.

Precios por defecto (placeholders): término de energía 120–180 €/MWh,
excedente 40–60 €/MWh, captura en mercado 40 €/MWh (ya en `Economics`).

---

## 9. Salidas

Columnas nuevas en `parcel_pv_scenarios.csv` y en el resumen de tejados:

* Técnica: `module_tech`, `dc_ac_ratio`, `inverter_class`, `p_ac_kw`,
  `pr_equivalent`, todas las pérdidas `loss_*`, `dc_cable_section_mm2`,
  `ac_cable_length_m`.
* Conexión: `grid_level`, `connection_node_id`, `connection_distance_m`, `assignment_method`, `node_available_mw`, `capacity_date`,
  `line_type`, `grid_capacity_exceeded`, `grid_capacity_unknown`, `mv_topology_incomplete`, `grid_rules_assumed`.
* Costes: `capex_*_eur` (§5.1), `capex_eur_wp`, versiones `_low/_high` de
  `capex_eur`, `npv_eur`, `lcoe_eur_mwh`.
* Agronomía: `par_reduction_mean`, `par_reduction_p10`,
  `relative_agri_production`, `relative_agri_production_low`, `laor`,
  `fv_standard_mwh`, `fv_ratio`, `land_loss_frac`, banderas `compliant_*`,
  `cap_eligible`, `win_rate`.

Capas GPKG nuevas: `ppv_best_compliant` (mejor que cumple la regla del 40 %),
`connection_lines` (trazado recto de conexión), y en tejados `pv_best_economic`.

---

## 10. Pruebas y validación

Crear `tests/` con pytest (extra `dev` ya lo declara):

1. **Pérdidas:** cable DC con caso de libro (I, L, S → ΔV); factor I²R anual
   en (0.4, 0.7); `f_temp` en Lleida en (0.92, 0.97) para rack ventilado;
   PR equivalente dentro de los rangos de §3.
2. **Costes:** los cinco casos de cordura de §5.2; razón elevada/suelo
   parecida a las guías IT; monotonía (más metros → más coste).
3. **Conexión:** árbol de decisión en los bordes (15, 100, `mv_max_kw` kW);
   capacidad insuficiente limita la potencia; las pérdidas de línea crecen con
   la distancia.
4. **Luz al cultivo:** el trazado 2D coincide con la fórmula de cobertura en
   los límites; coincide con la fracción de suelo sombreado de `pvlib.bifacial`
   dentro del 5 %; τ = 1 da reducción 0.
5. **Regla del 40 %:** un caso sintético donde el mejor por VAN viola la regla
   y el seleccionado es otro; `allow_crop_change=False` no cambia cultivo.
6. **Regresión:** con `performance_ratio=0.80` y costes planos, los
   resultados de Alpicat no cambian respecto a la versión actual.
7. **Cordura externa:** LCOE de suelo fijo y agrivoltaica frente a la figura
   14 de las guías IT (55–69 y 73–93 €/MWh en 2022) después de reescalar
   módulos a precios 2026: el orden y las diferencias relativas (~+35 %
   herbáceos, ~+10 % permanentes) deben mantenerse. El piloto IRTA de
   Mollerussa (165 kW, 2,880 m², 813 k€ ≈ 4.9 €/Wp) es investigación con
   monitorización intensiva: sirve como cota superior, no como referencia.

---

## 11. Fases (una PR por fase)

| Fase | Contenido | Ficheros | Criterio de cierre |
|---|---|---|---|
| F0 | Infraestructura: `pv_catalogue.py` (dataclasses + carga YAML), `greenshadow/data/`, `tests/`, pvlib en extras | nuevos + `setup.py` | Carga el catálogo; tests vacíos pasan; nada cambia en resultados |
| F1 | Cadena de pérdidas + factores de sitio (temperatura, IAM, recorte, I²R) + `t2m`/viento en ERA5-Land | `site_factors.py`, `weather.py`, `dimensionate.py`, `parcel_pv.py` | Tests 1 y 6; PR equivalente en rango |
| F2 | Costes desglosados en parcelas + economía de tejados + racks Este-Oeste + formatos estándar 1762/2278/2382 × 1134 | `pv_catalogue.py`, `parcel_pv.py`, `dimensionate.py`, nuevo `rooftop_economics.py` | Test 2; tabla `describe_catalogue` generada; comparación antes/después de Alpicat en CHANGELOG |
| F3a | Datos de red: OSM (extracto Geofabrik + pyrosm, reutilizando hypercadaster_ES), lector CSV normalizado de distribuidoras españolas con inferencia de huso, cruce OSM ↔ distribuidora, indicadores de calidad OSM; extracción del mapa CNMC solo si sus capas resultan públicas | `grid_data.py`, `pipelines/catalonia.py` | Capas `grid/grid_nodes.gpkg`, `grid/grid_lines.gpkg` de Alpicat; informe de cruce; test con un CSV de muestra |
| F3b | Conexión a red: árbol por país, asignación (`least_cost`, `nearest`, `voronoi`, `service_area`, `feeder`), capacidad independiente y secuencial, pérdidas de línea | `grid_connection.py`, `parcel_pv._value`, `rooftop_economics.py`, pipeline | Test 3; capa `connection_lines`; la suma secuencial por nudo nunca supera su capacidad |
| F4 | Luz al cultivo trazada, cultivo declarado (`crop_assignment="declared"`), catálogo `crops.yaml`, regla del 40 %, banderas normativas, selección robusta y matriz informativa cultivo × sistema | `crop_light.py`, `parcel_pv.py`, `crops.yaml` | Tests 4 y 5; capa `ppv_best_compliant`; matriz CSV |
| F4b | Esquema de parcela tipo fiboa, `CropSourceAdapter`, tablas de correspondencia SIGPAC/HCAT; adaptador de Portugal (fiboa/IFAP) y de red de Portugal (E-REDES `capacidade-rececao-rnd`) | `rural_parcels.py`, `pipelines/`, `data/crop_mappings/` | Alpicat sin cambios; un municipio de Alto Alentejo ejecuta parcelas y red de punta a punta |
| F5 | Módulos semitransparentes, `apv_overhead_st`, `apv_overhead_low`, `apv_overhead_tracking` con política agrícola | `parcel_pv.py`, `crop_light.py` | Escenarios nuevos en la salida de Alpicat |
| F6 | Monte Carlo y `win_rate`, agregación de parcelas para conexión (opcional), docs (`parcel_pv.md`, `rooftop_pv.md`, `docs/pv_catalogue_table.md`), CHANGELOG | varios | Ejecución completa de Alpicat; docs al día |
| F7 | Manual con figuras en `docs/manual/` (§13), generado y comprobado por `helpers/build_manual.py` | `docs/manual/`, `docs/images/manual/`, `helpers/build_manual.py`, `docs/README.md` | `build_manual.py --check` pasa; una ficha por sistema del catálogo; ejemplos coinciden con Alpicat |
| F8 | Precios: fijo configurable por defecto; precios horarios del día siguiente de ENTSO-E por zona de oferta (API con token o CSV exportado de la web); precio de captura por clase de orientación y escenario (`price_mode="capture"`) | nuevo `prices.py`, `site_factors.py`, `parcel_pv.py`, pipeline | Tests de lectura y captura; Alpicat sin cambios con precio fijo |
| F9 | Friuli-Venezia Giulia: parcelas catastrales (WFS de la Agenzia delle Entrate), cultivo (EUCROPMAP + CTRN; la declaración no es abierta), LiDAR regional, red OSM + cabine primarie con indicadores de saturación (§14.1) | `pipelines/fvg.py`, `fvg_data.py`, `parcel_sources.py`, `grid_data.py`, `data/crop_mappings/` | Un municipio de FVG de punta a punta (Pradamano: parcelas y red; energía al llegar las teselas LiDAR) |
| F9b | Alto Alentejo con LiDAR: área de la CAOP por freguesia o concelho, LiDAR de la DGT (CDD, cliente propio `pt_data.CDDClient`), parcelas IFAP y red E-REDES de F4b (§14.3) | `pipelines/portugal.py`, `pt_data.py` | Una freguesia de Avis de punta a punta |
| F10 | Creta: líneas AT del socio + OSM, margen de conexión de HEDNO, capas de exclusión del socio, parcela y cultivo según lo que entregue HMU (§14.2) | `pipelines/crete.py`, `grid_data.py`, `rural_parcels.py` | Un municipio de Creta de punta a punta |

En el pipeline (`pipelines/base.py`), las opciones nuevas entran por
`PipelineConfig.parcel_pv_options` y `roof_pv_options`; añadir a
`PipelineConfig`: `catalogue_path`, `grid_sources` (lista de fuentes de
capacidad: URL o fichero local por distribuidora), `grid_assignment`
(método de §6.3), `grid_capacity_mode` y `crop_source`.

Orden recomendado: F0 → F1 → F2 → F3a → F3b → F4 → F4b → F5 → F6 → F7. F3a y
F4b no dependen del resto y pueden ir en paralelo si hay dos sesiones. F7 (el
manual, §13) va al final, cuando todo lo anterior está integrado y validado.
F8–F10 (revisión 5) amplían el plan cerrado: F8 no depende de nada; F9 y F10
son independientes entre sí, y cada una actualiza el manual (capítulo 13).

---

## 13. F7: Manual con figuras en `docs/`

Se escribe cuando F0–F6 están integradas, para documentar lo que el código
hace de verdad, no lo que este plan proponía. Donde el código se haya
apartado del plan, manda el código, y el manual lo dice.

### 13.1 Ubicación, idioma y convenciones

* Carpeta `docs/manual/`, un fichero por capítulo, más `docs/manual/README.md`
  con el índice. Figuras en `docs/images/manual/`, con el sufijo
  `_alpicat` cuando salen de datos reales, como el resto de imágenes del
  repositorio.
* En inglés, como el resto de `docs/`. Opcional después: versión en castellano
  en `docs/manual/es/`.
* Añadir el manual a la tabla de `docs/README.md` y ampliar el diagrama
  mermaid de la cadena con las cajas nuevas: datos de red, conexión, modelo de
  cultivo, pérdidas y costes, economía, selección.
* Cada fórmula del manual enlaza a la función que la implementa
  (`greenshadow/parcel_pv.py::project_cashflows`, etc.).

### 13.2 Figuras y tablas reproducibles

Ninguna figura ni número del manual se hace a mano:

* `helpers/build_manual.py` genera todas las figuras y todas las tablas
  numéricas. Lee el catálogo YAML, llama a las funciones de la librería
  (geometría de las secciones, luz al cultivo, pérdidas, costes, conexión) y,
  para las figuras de mapa, las salidas de la ejecución de Alpicat.
* Sin salidas de Alpicat, usa los casos sintéticos de los tests, para que el
  script corra en integración continua.
* Las tablas se insertan en los capítulos entre marcas
  `<!-- BEGIN GENERATED: nombre -->` y `<!-- END GENERATED: nombre -->`, que el
  script reescribe. El texto de alrededor es manual.
* `python helpers/build_manual.py --check` falla si alguna figura enlazada no
  existe o alguna tabla generada no coincide con el catálogo y el código
  actuales. Se añade como test.
* Estilo común: un color fijo por tipo de sistema (tejado, campo FV,
  agrivoltaica) en todas las figuras, paleta apta para daltonismo, unidades
  en los ejes, 150–200 ppp en PNG y SVG para los esquemas. Cada figura lleva
  pie con lo que muestra y de dónde salen los datos.

### 13.3 Contenido por capítulo

| Capítulo | Contenido | Figuras |
|---|---|---|
| `01_overview.md` | Qué calcula la librería en FV y agrivoltaica, la cadena completa, cómo se nombran los escenarios, cómo leer las salidas | Diagrama de la cadena ampliado; esquema de las salidas (capas GPKG y CSV) |
| `02_modules.md` | Tecnologías (opaco, bifacial, semitransparente) y formatos estándar | Los formatos 1762/2278/2382 × 1134 dibujados a escala; potencia por formato y tecnología; esquema de célula espaciada y transmitancia |
| `03_rooftop_systems.md` | Una ficha por sistema de cubierta (coplanar teja y chapa, rack Sur, rack Este-Oeste) | Por ficha: sección a escala con inclinación y separación de filas; planta sobre un tejado real de Alpicat; tabla de parámetros; desglose de capex |
| `04_parcel_systems.md` | Una ficha por sistema de parcela (campo fijo, seguidores 1 y 2 ejes, pastoreo, entre filas, elevado alto y bajo, elevado semitransparente, elevado con seguimiento, vertical bifacial, sobre filas y en calles de plantación existente) | Por ficha: sección a escala con altura libre, pitch, franja cultivada, envolvente del tractor y sombra a mediodía en los solsticios; planta del escenario sobre una parcela real (capas `ppv_*`); kWh/kWp en Alpicat; capex desglosado |
| `05_irradiance.md` | Resumen de las bases de irradiancia y de la sombra entre filas, remitiendo a los documentos existentes | Una figura de cada base, reutilizando las existentes cuando sirvan |
| `06_losses.md` | Cadena de pérdidas: temperatura, IAM, recorte, cables, inversor, transformador, línea | Cascada de energía desde el POA hasta la energía en el punto de conexión, por montaje; histograma de temperatura de célula; curva de potencia DC ordenada con el límite del inversor (recorte); pérdida en cable frente a longitud y sección |
| `07_costs.md` | Partidas de capex y opex, rangos, escala, fuentes y fechas | Barras apiladas de capex por sistema con bigotes bajo/alto; razones frente a las guías italianas; curva €/Wp frente a tamaño de instalación |
| `08_grid_connection.md` | Fuentes de red por país, cruce OSM ↔ distribuidora, árbol de decisión, métodos de asignación, capacidad secuencial | Árbol de decisión; mapa de Alpicat con subestaciones, líneas y capacidad; el mismo mapa con asignación Voronoi y con mínimo coste, lado a lado; ejemplo de reparto secuencial de capacidad en un nudo; mapa de calidad de OSM por municipio |
| `09_crop_light_and_yield.md` | Luz al cultivo trazada en 2D, calendario de cultivo, respuesta a la sombra, definición de `R` y regla del 40 % | Rayos solares y sombra sobre la sección de cada tipo de sistema a varias horas; perfil de reducción de luz a lo ancho del pitch; reducción por mes según el calendario; curvas de respuesta por cultivo con sus tres variantes y la línea del 60 %; ejemplo numérico de `R` paso a paso |
| `10_compliance_and_selection.md` | Marcos normativos, selección por parcela, robustez | Tabla de marcos con sus umbrales; frente de Pareto energía frente a `R` coloreado por VAN para una parcela real; matriz cultivo × sistema en mapa de calor; histograma de `win_rate` |
| `11_economics.md` | Flujos de caja, VAN, TIR, LCOE, LER; tejado con autoconsumo | Flujos de caja anuales de un escenario; LCOE por sistema frente a la figura 14 de las guías italianas; autoconsumo frente a potencia en un edificio |
| `12_worked_examples.md` | Un edificio y una parcela de Alpicat de principio a fin, con todos los números intermedios | Las figuras de los capítulos anteriores aplicadas a esos dos casos |
| `13_regions_and_data.md` | Fuentes de parcelas, cultivos y red de los cuatro pilotos y su estado | Mapa de cobertura de datos por piloto |
| `14_limitations.md` | Qué no hace, qué es provisional, qué falta calibrar | — |
| `appendix_parameters.md` | Todas las tablas del catálogo YAML con valores, rangos, fuentes y fechas | Tablas generadas |

### 13.4 Criterio de cierre

* `build_manual.py` regenera todo desde cero y `--check` pasa.
* Cada sistema del catálogo tiene su ficha con sección a escala y planta real;
  ningún sistema queda sin documentar (el script lo comprueba contra el
  catálogo).
* Los ejemplos del capítulo 12 coinciden con las salidas de la ejecución de
  Alpicat.
* `docs/README.md` enlaza el manual y el diagrama de la cadena está al día.

---

## 12. Preguntas abiertas

Resueltas en rev. 2: tamaños de módulo (§2.2), fuentes de red (§6.2),
cultivo declarado (§7.1, §7.7).

Resueltas el 2026-11-09:

1. **Alcance de la regla del 40 %:** sobre **toda la parcela** (`S_tot`, como
   el criterio catalán), tal como define §7.1.
2. **Economía de tejados:** **sin autoconsumo** en esta iteración. F2 da
   capacidad, capex desglosado y LCOE por edificio y escenario; no hay
   perfiles de consumo, ni `size_to_load`, ni VAN con autoconsumo (§8.2 queda
   para una iteración posterior).

Resueltas el 2026-11-11 (revisión 5):

3. **Precios de referencia:** por defecto, un precio fijo configurable (40
   €/MWh, tasa de descuento 6 %). Como opción, los precios horarios del día
   siguiente de ENTSO-E por zona de oferta: España, Italia Norte, Portugal y
   Grecia. Hecho en F8.
4. **Accesos de datos:** el usuario ha aportado fuentes para FVG y material
   del socio para Creta (§14):
   - **FVG, parcela:** catastro italiano, Agenzia delle Entrate.
   - **FVG, cultivo:** declaraciones de la PAC en el visor WebGIS Eagle FVG
     (capas "Superfici ammissibili", "Prati stabili").
   - **FVG, LiDAR:** IRDAT, conjunto 11647.
   - **FVG, saturación de subestaciones:** cuatro PDF.
   - **Creta:** las capas GIS del socio (`crete_files`).

   Siguen pendientes las reglas de conexión BT/MT de Italia, Portugal y
   Grecia para `grid.<país>` (hoy "como ES"), y la parcela y el cultivo de
   Creta.
5. ~~**Mapa de la CNMC.**~~ Resuelta en F3a (2026-11-09): las capas son
   públicas y se leen sin token; el ítem no declara licencia ni condiciones
   de uso propias, y la CNMC indica que el mapa no es vinculante.

---

## Fuentes

* Ministero della Transizione Ecologica, CREA, GSE, ENEA, RSE, *Linee Guida in
  materia di Impianti Agrivoltaici*, junio 2022 (requisitos A–E, LAOR,
  costes §4).
* sun.store PV Index, octubre 2026, vía PV Tech:
  https://www.pv-tech.org/european-solar-module-and-inverter-prices-rose-in-october/
* Instrucción técnica catalana de agrivoltaica y piloto IRTA Mollerussa:
  https://www.energy-box.com/post/catalonia-introduces-spain-s-first-agrovoltaics-technical-guidelines-launches-pilot-projects
* Agrivoltaica elegible para la PAC en España (modificación RD 1048/2022):
  https://www.pv-tech.org/agripv-projects-in-spain-now-eligible-for-farming-subsidies/
* Schindele et al. (2020), *Applied Energy*; Fraunhofer ISE, *Agrivoltaics:
  opportunities for agriculture and the energy transition* (2020).
* Laub et al. (2022), respuesta de cultivos a la sombra (ya citado en
  `parcel_pv.py`).
* Marco español de autoconsumo y conexión: RD 244/2019 (autoconsumo, umbrales
  15 kW y 100 kW), RD 1183/2020 (acceso y conexión), RD 1699/2011 (conexión en
  BT ≤100 kW). Verificar redacción vigente antes de codificar umbrales.
* Formato estándar de módulo 2382 × 1134 mm (acuerdo de julio 2023):
  https://www.pv-tech.org/industry-updates/leading-manufacturers-reach-consensus-on-initiative-for-standardization-of-dimensions-for-rectangular-silicon-wafer-modules/
* Capacidad de acceso de e-distribución (CSV/XLSX mensuales):
  https://www.edistribucion.com/es/red-electrica/nodos-capacidad-red/capacidad-generacion.html
* CNMC, mapas de capacidad de las redes (abril 2026):
  https://www.cnmc.es/prensa/mapas-capacidad-redes-electricas-20260415
* Normalización del formato de publicación de capacidades (resolución CNMC
  30-04-2025):
  https://www.osborneclarke.com/es/insights/la-cnmc-estandariza-la-informacion-sobre-capacidades-de-acceso-que-deben-publicar-los
* E-REDES, capacidad de recepción de la red de distribución (Portugal):
  https://e-redes.pt/en/news/2024/01/10/launch-map-reception-capacity-national-distribution-network
  y https://opennetzero.org/ep-electricidade-de-portugal-e-redes/reception-capacity-in-the-national-distribution-network-rnd
* HEDNO, conexiones de renovables (Grecia):
  https://www.deddie.gr/en/services/renewable-energy-sources/connections-of-the-renewable-energy-resources-res-plants/
* GSE, mapa de cabine primarie para comunidades energéticas:
  https://ediltecnico.it/comunita-energetiche-rinnovabili-cer-online-mappa-gse-interattiva-cabine-primarie/
* EuroCrops v2 (Claverie et al., ESSD 2026):
  https://essd.copernicus.org/articles/18/4075/2026/essd-18-4075-2026.html
* Parcelas de Portugal en formato fiboa:
  https://data.source.coop/ftw/harmonized-field-data/pt/AGENTS.md
* POWERUP D3.2, tablas 7-3 a 7-6 (fuentes de datos por piloto).

---

## 14. F9, F9b y F10: Friuli-Venezia Giulia, Alto Alentejo y Creta (revisión 5)

Material aportado el 2026-11-11, revisado antes de planificar. Las dos
fases siguen el patrón de F4b: un pipeline de región sobre
`pipelines/base.py`, adaptadores de parcela y cultivo con el esquema común, y
un `GridDataAdapter`.

### 14.1 F9: Friuli-Venezia Giulia

**Parcela: catastro (Agenzia delle Entrate).**
- El WFS INSPIRE `https://wfs.cartografia.agenziaentrate.gov.it/inspire/wfs/owfs01.php`
  sirve `CP:CadastralParcel` y `CP:CadastralZoning`.
- Admite consulta por recuadro, en EPSG:6706, con paginación
  (`STARTINDEX`). Licencia CC BY 4.0.
- Probado el 2026-11-11 cerca de Udine. Devuelve polígonos con un
  identificador del tipo `IT.AGE.PLA.C817_005500.204`: código catastral del
  municipio, hoja (foglio) y parcela (particella).
- Es la geometría de propiedad, no la del recinto agrícola: una parcela
  catastral puede tener varios cultivos.

**Cultivo: declaraciones de la PAC en Eagle FVG.**
- El visor público (`https://eaglefvg.regione.fvg.it/eagle/main.aspx?configuration=guest`)
  tiene las capas "Superfici ammissibili" y "Prati stabili".
- Su ficha de objeto da la superficie admisible y el uso declarado:
  seminativi, vigneto, oliveto, prato…
- Por hacer:
  - averiguar si hay un WMS/WFS detrás (IRDAT publica un servicio WMS
    regional) y si la capa se puede descargar;
  - si solo hay consulta por objeto, cruzar por parcela catastral con
    `GetFeatureInfo` o pedir la capa a APEFVG.
- Correspondencia uso FVG → HCAT → grupo interno en
  `data/crop_mappings/fvg.csv`.
- Los prati stabili (pastos permanentes protegidos por ley regional) se
  marcan como no transformables.

**LiDAR: IRDAT, conjunto 11647.**
- "Clouds relief points LIDAR RAFVG 2017-2020": LAZ, 16 puntos/m² por debajo
  de 1000 m (10 por encima), precisión 15 cm.
- CRS RDN2008 / UTM 33N (EPSG:6708), alturas elipsoidales y ortométricas.
- Se descarga por teselas de la nube de IRDAT (enlaces enviados por IRDAT
  el 2026-11-17); índice de teselas en `GRIGLIEGEO:QU_LAS_LIDAR_FVG` y
  `GRIGLIEGEO:QU_DTM_LIDAR_FVG`.
- Con él, el pipeline de FVG hace DSM, DEM, tejados y filas como el catalán:
  `build_digital_model_from_lidar_tiled` ya lee LAZ.
- Sin él, queda la vía DEM (Copernicus), ya prevista en `pipelines/base.py`.

**Red y saturación (PDF en `fvg_folder`).** Ninguno da la capacidad por
subestación en MW, pero sí indicadores que se pueden cruzar con las cabine
primarie de OSM:

| Fichero | Qué aporta | Uso |
|---|---|---|
| `Inversioni_di_flusso_2025_FVG.pdf` (e-distribuzione, 28/02/2026) | Lista nacional de secciones AT/MT con inversión de flujo ≥ 1 % y ≥ 5 % del tiempo en 2025; 66 filas en FVG (cabina primaria y sección) | Tabla extraída con `pdftotext -layout` → CSV versionado; bandera `reverse_flow_1pct` / `reverse_flow_5pct` por nudo, cruzado por nombre con OSM |
| `E-Distribuzione_Presentazione 21_04_26.pdf` | FVG: 45 cabine primarie, 2.7 GW instalados (1.6 GW renovables), *hosting capacity* 2025 de 485 MW sin solicitudes en curso; disponibilidad de los transformadores AT/MT; áreas "virtualmente" críticas por municipio (rojo: 65 municipios, naranja: 136) | Contexto regional en el manual; el mapa de áreas críticas por municipio, si se extrae, da una bandera de saturación por municipio |
| `Terna_Presentazione 21_04_2026.pdf` | Solicitudes de conexión renovable en la red AT por región; Programación Territorial Eficiente | Contexto; sin dato por nudo |
| `A_Spatial_Multicriteria_Analysis_…pdf` | Análisis multicriterio de áreas aptas para agrivoltaica en Italia, por región | Referencia para el manual (exclusiones, criterios) |

Con esto, `available_mw` sigue en NaN (`grid_capacity_unknown=True`). Los
nudos ganan las banderas de inversión de flujo, que se precalculan por
escenario como el resto de la conexión, para que la web las muestre, y la
del municipio crítico si se extrae.

**Precios:** zona `IT_NORD` (F8).

**Criterio de cierre:** un municipio de FVG de punta a punta, con:
- parcelas catastrales y su cultivo (o la bandera de cultivo desconocido);
- energía de la LiDAR regional;
- conexión precalculada con las banderas de saturación;
- el capítulo 13 del manual actualizado.

### 14.2 F10: Creta

**Lo que hay en `crete_files`.** `GIS_Data_Crete_October_2026.zip`, en
EPSG:2100 (GGRS87), dividido en mitad Este y mitad Oeste:

| Grupo | Capas | Uso |
|---|---|---|
| Red | `Operating_Power_Network_Crete_{E,W}`: 13 líneas de transporte (AT) existentes, sin subestaciones ni tensión | Completar OSM: líneas y su trazado; las subestaciones salen de OSM |
| Carreteras | `Roads_Crete_{E,W}` | Acceso; distancia a carretera (indicador del Excel del socio) |
| Protección | Natura 2000, áreas protegidas y sus zonas, corredores ecológicos, hábitats de aves y especies, yacimientos arqueológicos, monumentos | Exclusiones de parcela, como `preserved_areas` en Cataluña (`rural_parcels`) |
| Agua | Zonas inundables, ríos, lagos, aguas costeras y de transición, acuíferos | Exclusión (inundables, cauces) o bandera |
| Objetivos | Licencias eólicas (instalación, explotación, producción, en evaluación) | Fuera de alcance (eólica) |
| Socioeconomía | Población y empresas (xlsx) | Fuera de alcance |

`Crete_Isolines.dwg` son curvas de nivel (DWG), que sustituyen al DEM de
Copernicus. El 2026-11-12 el usuario pidió usarlas para el DEM. Son un DWG
de AutoCAD 2018 (AC1032), que el controlador CAD de GDAL (solo DWG R2000)
no abre: `helpers/dwg_contours.py` las convierte a GeoPackage con
Aspose.CAD (desviaciones de F10), y el pipeline las toma por defecto.

`GISLayers_Crete_October2026.xlsx` lista los indicadores del caso de uso
CRE-UC1 y su disponibilidad. Marca como disponibles:
- parcelas catastrales, cultivo, regadío e invernaderos;
- cubierta del suelo, pendiente y orientación.

Ninguno de ellos viene en el zip: **hay que pedírselos a HMU**.

**Congestión: HEDNO (ΔΕΔΔΗΕ) WebAPE**
(`https://apps.deddie.gr/WebAPE/main.html`), citado en el Excel:
- es el mapa público de márgenes para renovables por subestación AT/MT y
  por línea MT;
- el visor carga los datos de un servicio JSON propio.

Antes de leerlo de forma automática hay que confirmar con HMU/HEDNO que está
permitido, o pedir la exportación. Así queda pendiente de autorización. El
2026-11-11 no se hizo ninguna consulta automática al servicio.

**Precios:** zona `GR`. Creta está unida al continente (enlaces de 2021 y
2025) y casa en la zona griega.

**Criterio de cierre:** un municipio de Creta con:
- parcelas (las de HMU, o en su defecto rejilla o catastro);
- exclusiones de las capas del socio;
- red OSM + líneas AT del socio, y márgenes de HEDNO si se autorizan;
- energía sobre el DEM;
- el capítulo 13 del manual actualizado.

**Hecho (F10, 2026-11-12).** `python -m greenshadow.pipelines crete <lugar>`:
- **Área:** municipios y unidades municipales de OSM (`crete_data.crete_area`).
- **Terreno:** `pipelines/dem_terrain.py`, un DEM como DSM y DEM: GLO-30 de
  Copernicus a 10 m, o las curvas de nivel del socio con GLO-30 de relleno.
- **Parcelas:** las del catastro donde existe (WFS de la Región de Creta),
  celdas de 100 m en el resto, hasta que HMU entregue las suyas
  (`--parcels-file`); edificios de Overture recortados; cultivo de
  EUCROPMAP, CORINE 2018 y OSM (`parcel_sources.CreteAdapter`).
- **Exclusiones y banderas:** invernaderos (OSM), yacimientos
  arqueológicos, lagos y aguas de transición excluyen; Natura 2000, áreas
  protegidas, corredores, zonas inundables y hábitats se informan
  (`<capa>_share`).
- **Red:** OSM + líneas AT del socio + márgenes de HEDNO si llega una
  exportación (`grid_data.load_crete_grid`).
- **Municipio de prueba:** la unidad municipal de Tympaki (Heraklion,
  156 km², llanura de Mesara), sobre GLO-30, ERA5-Land 2023:
  - 15.842 celdas, 10.044 agrícolas (olivo 6.319, desconocido 3.410);
    excluidas 802 por yacimientos, 106 por invernaderos;
  - 76.083 escenarios; el mejor es campo FV en 10.019 celdas (sobre todo
    tiendas Este-Oeste a 10°, 1,37 MWp/ha) y agrivoltaica en 9; 3.754
    celdas tienen un sistema que mantiene el 60 % de la producción;
  - FV fija al sur: 1.656 kWh/kWp en celdas llanas (Alpicat 1.647),
    1.485 en pendientes de más de 20°;
  - unos 20 minutos de punta a punta (parcelas 7 min la primera vez,
    sombras 486 posiciones en GPU, planificador 9 min).
- **Con las curvas del socio** (2026-11-12, el mismo municipio): dan el
  93 % de las celdas del DEM; 4 de las 2.605 curvas cercanas se descartan.
  La llanura sale más plana que en GLO-30, que incluye olivos e
  invernaderos: 3.796 celdas con pendiente < 2° frente a 1.998. El
  resultado apenas cambia: campo FV en 10.023 celdas, agrivoltaica en 9,
  12.762 MWp y 18.724 GWh/año; FV fija 1.644 kWh/kWp en llano, 1.505 en
  pendientes de más de 20°; VAN total +0,4 %. Los resultados solo con
  GLO-30 quedan en `Tybakio/glo30_only/`.

### 14.3 F9b: Alto Alentejo con LiDAR

El 2026-11-11 el usuario aportó el descargador comunitario del Centro de
Dados de la DGT ([dgtcd_downer](https://github.com/qgispt/dgtcd_downer)).
Con él, F4b gana el terreno que le faltaba.

* **Área:** CAOP 2025, una freguesia o un concelho
  (`Hosted/FreguesiaCAOP2025`, capa 7, en PT-TM06).
* **LiDAR:** el levantamiento nacional de la DGT, en LAZ.
  - El CDD exige cuenta y aún no tiene API pública. El cliente inicia
    sesión por el formulario de la web, busca en su catálogo STAC y
    descarga las teselas que tocan el área.
  - Colecciones: `LAZ`, `MDS-50cm`, `MDT-50cm`, `MDS-2m`, `MDT-2m`.
  - Se usa `LAZ`, para separar vegetación y edificios como en Cataluña.
* **Parcelas y red:** las de F4b, sin cambios.
* **Precios:** zona `PT`.
* **Criterio de cierre:** una freguesia de Avis de punta a punta.
  Pendiente de la cuenta del CDD.

