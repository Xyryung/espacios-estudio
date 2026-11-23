# Guía de etiquetado

Gracias por ayudar. Tu trabajo es decir, para cada puesto y en cada momento del video, en qué
estado está. Con eso se mide si el sistema acierta, así que la regla más importante es:
**etiqueta lo que ves, no lo que crees que el sistema diría.**

## Los tres estados

| Estado | Cuándo | Ejemplos |
|---|---|---|
| **LIBRE** | No hay nadie y no hay nada que reserve el puesto | silla vacía; silla movida sin nada encima; una persona que solo **pasa** caminando |
| **OBJETO** | No hay persona, pero hay algo que ocupa o reserva el puesto | mochila en la silla; libro o laptop sobre la mesa sin dueño sentado |
| **PERSONA** | Hay una persona usando el puesto | sentada leyendo, escribiendo, o muy quieta; también si se inclina o se levanta un instante sin irse |

Casos difíciles:

- **Persona que pasa caminando**: sigue siendo LIBRE (no se queda).
- **Persona que se sienta 5 segundos y se va**: márcalo solo si se queda más de unos 10 s.
- **Persona que se levanta y deja la mochila**: el cambio a OBJETO es cuando la persona sale del puesto.
- **Persona que vuelve**: el cambio a PERSONA es cuando se sienta, no cuando se acerca.
- **Silla movida sin nada**: LIBRE.
- Si dudas, elige lo que diría un estudiante que llega buscando puesto: ¿puedo sentarme ahí? Si la
  respuesta es "no, alguien lo está usando", es PERSONA; si es "no, alguien lo reservó", es OBJETO.

## Cómo usar la herramienta

```powershell
python tools/label_tool.py data/sessions/s01.mp4 --rois knowledge/rois/mesa.json --session s01 --out data/labels/s01_TUNOMBRE.csv
```

No se etiqueta cuadro por cuadro: se marcan **los cambios**.

1. Al abrir, el video está en el segundo 0. Para cada puesto: pulsa su número (1, 2, 3) y luego su
   estado inicial (`l` libre, `o` objeto, `p` persona). Todos los puestos necesitan estado inicial.
2. Pulsa `espacio` para reproducir. Cuando un puesto cambie de estado, pausa con `espacio`.
3. Ajusta al momento exacto con `a`/`d` (1 segundo) o `A`/`D` (10 segundos).
4. Pulsa el número del puesto y su nuevo estado. El color del recuadro cambia.
5. Sigue hasta el final. `s` guarda; `q` guarda y sale. Puedes cerrar y volver: retoma donde quedaste.

| Tecla | Acción |
|---|---|
| `espacio` | reproducir / pausar |
| `d` / `a` | +1 s / −1 s |
| `D` / `A` | +10 s / −10 s |
| `+` / `-` | más rápido / más lento |
| `1`…`9` | elegir puesto |
| `l` / `o` / `p` | el puesto elegido pasa a LIBRE / OBJETO / PERSONA desde este momento |
| `z` | deshacer la última marca |
| `s` / `q` | guardar / guardar y salir |

## Reglas para que la medición valga

- Trabaja **solo**: no mires las etiquetas de la otra persona ni la salida del sistema.
- La precisión de ±1 s es suficiente.
- Al terminar, se comparan las dos etiquetas con `tools/agreement.py`; los desacuerdos se resuelven
  viendo el video juntos, y queda una etiqueta final por sesión.
