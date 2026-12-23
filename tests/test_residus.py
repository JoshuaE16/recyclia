import unittest

from residus import CATEGORIES, classificar_etiqueta, confianca_per_contenidor


class ClassificarEtiquetaTest(unittest.TestCase):
    def test_assigna_el_contenidor_correcte(self):
        casos = {
            "pop bottle, soda bottle": "groc",
            "carton": "blau",
            "wine bottle": "verd",
            "Granny Smith": "marro",
            "diaper, nappy, napkin": "gris",
        }
        for etiqueta, esperat in casos.items():
            with self.subTest(etiqueta):
                self.assertEqual(classificar_etiqueta(etiqueta), esperat)

    def test_no_confon_paraules_que_contenen_un_residu(self):
        for etiqueta in ("pelican", "American lobster, Northern lobster", "volcano", "sunglass", "leafhopper"):
            with self.subTest(etiqueta):
                self.assertEqual(classificar_etiqueta(etiqueta), "desconegut")

    def test_cap_etiqueta_es_repeteix_en_dos_contenidors(self):
        totes = [e for categoria in CATEGORIES.values() for e in categoria.etiquetes]
        self.assertEqual(len(totes), len(set(totes)))


class ConfiancaPerContenidorTest(unittest.TestCase):
    def test_suma_nomes_les_prediccions_del_mateix_contenidor(self):
        prediccions = [("water bottle", 0.5), ("pop bottle, soda bottle", 0.2), ("wine bottle", 0.1)]
        resultat = confianca_per_contenidor(prediccions)
        self.assertAlmostEqual(resultat["Contenidor GROC"], 0.7)
        self.assertAlmostEqual(resultat["Contenidor VERD"], 0.1)


if __name__ == "__main__":
    unittest.main()
