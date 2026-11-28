
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datos"

SENALES = {
    "energia_baja": "Energía inferior a 5/10",
    "interes_bajo": "Interés inferior a 5/10",
    "sueno_reducido": "Sueño inferior a 6 horas",
    "descenso_sueno": "Reducción del sueño de 1,5 horas o más",
    "sangrado": "Presencia de sangrado menstrual",
    "energia_interes": "Energía e interés bajos simultáneamente",
    "sueno_energia": "Sueño reducido y energía baja",
}


def leer_csv(nombre):
    with (DATA / nombre).open(
        encoding="utf-8-sig", newline=""
    ) as archivo:
        return list(csv.DictReader(archivo))


def cargar_datos():
    perfiles = leer_csv("perfiles.csv")
    registros = defaultdict(dict)

    for fila in leer_csv("registros_diarios.csv"):
        registros[fila["id"]][int(fila["dia"])] = fila

    return perfiles, registros


def obtener_senales(registros, dia):
    actual = registros[dia]

    energia = float(actual["energia_0a10"])
    interes = float(actual["interes_0a10"])
    sueno = float(actual["sueno_horas"])

    energia_baja = energia < 5
    interes_bajo = interes < 5
    sueno_reducido = sueno < 6

    descenso_sueno = False

    if dia > 1 and dia - 1 in registros:
        sueno_anterior = float(
            registros[dia - 1]["sueno_horas"]
        )
        descenso_sueno = sueno_anterior - sueno >= 1.5

    valores = {
        "energia_baja": energia_baja,
        "interes_bajo": interes_bajo,
        "sueno_reducido": sueno_reducido,
        "descenso_sueno": descenso_sueno,
        "sangrado": actual["sangrado"] != "sin_sangrado",
        "energia_interes": energia_baja and interes_bajo,
        "sueno_energia": sueno_reducido and energia_baja,
    }

    return [
        nombre for nombre, presente in valores.items()
        if presente
    ]


def resultado_posterior(registros, dia):
    siguientes = [dia + 1, dia + 2, dia + 3]

    if not all(d in registros for d in siguientes):
        return None

    return all(
        float(registros[d]["animo_0a10"]) < 5
        for d in siguientes
    )


class AgenteAsociativo:
    def __init__(self):
        self.exitos = defaultdict(int)
        self.fallos = defaultdict(int)
        self.total = 0
        self.positivos = 0

    def intensidad(self, senal):
        exitos = self.exitos[senal]
        fallos = self.fallos[senal]

        return (exitos + 1) / (exitos + fallos + 2)

    def observar(self, senales, resultado):
        self.total += 1

        if resultado:
            self.positivos += 1

        for senal in senales:
            if resultado:
                self.exitos[senal] += 1
            else:
                self.fallos[senal] += 1

    def evaluar(self, senales):
        if not senales:
            return None

        disponibles = [
            senal for senal in senales
            if self.exitos[senal] + self.fallos[senal] > 0
        ]

        if not disponibles:
            return None

        return sum(
            self.intensidad(senal)
            for senal in disponibles
        ) / len(disponibles)

    def resumen(self):
        resultado = []

        for senal, descripcion in SENALES.items():
            exitos = self.exitos[senal]
            fallos = self.fallos[senal]
            total = exitos + fallos

            resultado.append({
                "senal": senal,
                "descripcion": descripcion,
                "experiencias": total,
                "coincidencias": exitos,
                "no_coincidencias": fallos,
                "intensidad": round(
                    self.intensidad(senal), 4
                ),
            })

        return sorted(
            resultado,
            key=lambda x: x["intensidad"],
            reverse=True,
        )


def procesar_perfiles(agente, perfiles, registros):
    historial = []

    for perfil in perfiles:
        identificador = perfil["id"]
        dias = registros[identificador]

        for dia in sorted(dias):
            resultado = resultado_posterior(dias, dia)

            if resultado is None:
                continue

            senales = obtener_senales(dias, dia)

            antes = {
                senal: agente.intensidad(senal)
                for senal in senales
            }

            agente.observar(senales, resultado)

            for senal in senales:
                historial.append({
                    "perfil": identificador,
                    "dia": dia,
                    "senal": senal,
                    "resultado": resultado,
                    "intensidad_anterior": round(
                        antes[senal], 4
                    ),
                    "intensidad_nueva": round(
                        agente.intensidad(senal), 4
                    ),
                })

    return historial


def evaluar_conjunto(agente, perfiles, registros):
    total = 0
    positivos = 0
    predicciones = []

    for perfil in perfiles:
        dias = registros[perfil["id"]]

        for dia in sorted(dias):
            resultado = resultado_posterior(dias, dia)

            if resultado is None:
                continue

            senales = obtener_senales(dias, dia)
            puntuacion = agente.evaluar(senales)

            total += 1
            positivos += int(resultado)

            predicciones.append({
                "perfil": perfil["id"],
                "dia": dia,
                "resultado": resultado,
                "puntuacion_asociativa": (
                    round(puntuacion, 4)
                    if puntuacion is not None
                    else None
                ),
            })

    return {
        "ventanas": total,
        "resultados_positivos": positivos,
        "predicciones": predicciones,
    }


def main():
    perfiles, registros = cargar_datos()

    entrenamiento = [
        p for p in perfiles
        if p["conjunto"] == "entrenamiento"
    ]

    validacion = [
        p for p in perfiles
        if p["conjunto"] == "validacion"
    ]

    prueba = [
        p for p in perfiles
        if p["conjunto"] == "prueba"
    ]

    agente = AgenteAsociativo()

    historial = procesar_perfiles(
        agente, entrenamiento, registros
    )

    resultado_validacion = evaluar_conjunto(
        agente, validacion, registros
    )

    resultado_prueba = evaluar_conjunto(
        agente, prueba, registros
    )

    salida = {
        "metodo": "aprendizaje_asociativo_incremental",
        "perfiles_entrenamiento": len(entrenamiento),
        "perfiles_validacion": len(validacion),
        "perfiles_prueba": len(prueba),
        "experiencias_procesadas": agente.total,
        "resultados_positivos": agente.positivos,
        "asociaciones": agente.resumen(),
        "historial_aprendizaje": historial,
        "validacion": resultado_validacion,
        "prueba": resultado_prueba,
    }

    destino = ROOT / "resultados_asociaciones.json"

    destino.write_text(
        json.dumps(salida, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nAPRENDIZAJE ASOCIATIVO - TBCM")
    print("--------------------------------")
    print("Perfiles de entrenamiento:", len(entrenamiento))
    print("Perfiles de validación:", len(validacion))
    print("Perfiles de prueba:", len(prueba))
    print("Experiencias procesadas:", agente.total)

    print("\nASOCIACIONES APRENDIDAS")

    for asociacion in agente.resumen():
        print(
            f"{asociacion['descripcion']}: "
            f"{asociacion['intensidad']:.2%} "
            f"({asociacion['experiencias']} experiencias)"
        )

    print("\nEVALUACIÓN")
    print(
        "Ventanas de validación:",
        resultado_validacion["ventanas"]
    )
    print(
        "Ventanas de prueba:",
        resultado_prueba["ventanas"]
    )
    print("\nResultados guardados en:", destino.name)


if __name__ == "__main__":
    main()
