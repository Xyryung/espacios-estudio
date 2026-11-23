"""Sistema de Vision Artificial para Disponibilidad de Espacios de Estudio.

Layers (Hito 2, section 3):
  1. vision.descriptors   -> d1..d5 per seat ROI
  2. fuzzy.choquet        -> occupation grade G (Choquet integral, Sugeno lambda-measure)
  3. fuzzy.mamdani        -> seat state LIBRE / OBJETO / PERSONA (27 rules)
  4. pipeline.room        -> room availability NULA / BAJA / MEDIA / ALTA (9 rules)
"""

__version__ = "0.1.0"
