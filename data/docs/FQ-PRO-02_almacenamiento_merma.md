# FQ-PRO-02 Política interna de almacenamiento y control de merma

> DOCUMENTO FICTICIO. Creado para el proyecto académico FreshQuality AI. Describe procedimientos
> de una empresa inexistente. Las temperaturas y condiciones técnicas de conservación deben
> tomarse del manual del National Mango Board, no de este documento.

## 1. Objeto

Esta política de la empresa ficticia FreshQuality define cómo se controlan las cámaras de almacenamiento y cómo se usa la estimación de merma del sistema FreshQuality AI para decidir sobre cada lote. Su objetivo es reducir las pérdidas entre el ingreso del lote a cámara y su despacho.

## 2. Registro de condiciones de cámara

La temperatura y la humedad relativa de cada cámara se registran cada 4 horas en el formato FQ-REG-02. Si un registro se desvía del valor de consigna definido para la cámara, el operador debe avisar al supervisor de turno en un plazo máximo de 30 minutos. Los sensores de cada cámara se calibran una vez cada 6 meses y el certificado de calibración se archiva con los registros del área.

## 3. Rotación de inventario

Los lotes se despachan siguiendo el criterio FEFO (primero en vencer, primero en salir): sale primero el lote con menor vida útil restante, aunque haya ingresado después. Ningún lote debe permanecer en cámara más de 21 días sin una reevaluación de calidad documentada por Control de Calidad.

## 4. Uso de la estimación de merma

Cuando un lote ingresa a cámara, el supervisor registra en el sistema FreshQuality AI la temperatura, la humedad relativa, los días previstos de almacenamiento y el tipo de empaque (Caja, Malla o Granel). El sistema devuelve una merma estimada, un intervalo aproximado y un nivel de riesgo bajo, medio o alto. Esta estimación proviene de un modelo entrenado con datos sintéticos y se usa como apoyo, no como medición.

## 5. Acciones según el nivel de riesgo

Con nivel de riesgo bajo, el lote sigue el plan de almacenamiento normal. Con nivel de riesgo medio, el lote se reinspecciona cada 3 días y se prioriza en la rotación FEFO. Con nivel de riesgo alto, el lote se reinspecciona cada día, se informa al Jefe de Control de Calidad el mismo día y se evalúa adelantar su despacho o reclasificarlo a mercado nacional. Si el sistema muestra advertencias por valores fuera del rango de entrenamiento, la estimación se considera de baja confianza y el lote pasa a revisión humana obligatoria, sin importar el nivel de riesgo mostrado.

## 6. Merma real y mejora continua

Al despachar cada lote se registra la merma real observada en el formato FQ-REG-03. Una vez al mes, Control de Calidad compara la merma real con la estimada por el sistema y reporta las diferencias a la gerencia de operaciones, para decidir si el modelo debe reentrenarse con datos reales.
