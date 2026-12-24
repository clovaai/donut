"""Unit tests for Donut CORD-v2 receipt prediction normalization."""

from __future__ import annotations

import unittest

from api.services.receipt_parser import normalize_cord_prediction, parse_amount, parse_quantity


class TestParseAmount(unittest.TestCase):
    def test_indonesian_and_english_formats(self) -> None:
        self.assertEqual(parse_amount("25.000"), 25000.0)
        self.assertEqual(parse_amount("1.250.000"), 1250000.0)
        self.assertEqual(parse_amount("25,000"), 25000.0)
        self.assertEqual(parse_amount("1,250,000"), 1250000.0)
        self.assertEqual(parse_amount("25.000,00"), 25000.0)
        self.assertEqual(parse_amount("25,000.50"), 25000.5)
        self.assertEqual(parse_amount("Rp 36.000"), 36000.0)
        self.assertEqual(parse_amount("IDR 15.500"), 15500.0)
        self.assertEqual(parse_amount("25000"), 25000.0)
        self.assertEqual(parse_amount(18000), 18000.0)
        self.assertIsNone(parse_amount("abc"))
        self.assertIsNone(parse_amount(""))
        self.assertIsNone(parse_amount("-5000"))
        self.assertEqual(parse_amount("-5.000", allow_negative_as_abs=True), 5000.0)

    def test_parse_quantity(self) -> None:
        self.assertEqual(parse_quantity("2"), 2.0)
        self.assertEqual(parse_quantity("2x"), 2.0)
        self.assertEqual(parse_quantity("x3"), 3.0)
        self.assertEqual(parse_quantity("1.5"), 1.5)
        self.assertEqual(parse_quantity(4), 4.0)
        self.assertIsNone(parse_quantity("abc"))
        self.assertIsNone(parse_quantity("0"))


class TestNormalizeCordPrediction(unittest.TestCase):
    def test_single_dict_menu_and_extracted_total(self) -> None:
        raw = {
            "menu": {
                "nm": "Es Kopi Susu",
                "cnt": "2x",
                "unitprice": "18.000",
                "price": "36.000",
            },
            "sub_total": {
                "subtotal_price": "36.000",
                "tax_price": "3.600",
            },
            "total": {
                "total_price": "39.600",
                "cashprice": "50.000",
                "changeprice": "10.400",
            },
        }
        parsed = normalize_cord_prediction(raw)

        self.assertEqual(len(parsed.items), 1)
        self.assertEqual(parsed.items[0].name, "Es Kopi Susu")
        self.assertEqual(parsed.items[0].quantity, 2.0)
        self.assertEqual(parsed.items[0].unitPrice, 18000.0)
        self.assertEqual(parsed.items[0].totalPrice, 36000.0)
        self.assertEqual(parsed.items[0].rawPrice, "36.000")
        self.assertEqual(parsed.subtotal, 36000.0)
        self.assertEqual(parsed.tax, 3600.0)
        self.assertEqual(parsed.total, 39600.0)
        self.assertEqual(parsed.totalSource, "extracted")
        self.assertEqual(parsed.payment.method, "cash")
        self.assertEqual(parsed.payment.paidAmount, 50000.0)
        self.assertEqual(parsed.payment.changeAmount, 10400.0)
        self.assertEqual(parsed.warnings, [])

    def test_list_menu_fallback_from_subtotal(self) -> None:
        raw = {
            "menu": [
                {"nm": "Nasi Goreng", "cnt": "1", "price": "25.000"},
                {"nm": "Teh Manis", "cnt": "1", "price": "5.000"},
            ],
            "sub_total": {
                "subtotal_price": "30.000",
                "service_price": "1.500",
                "discount_price": "-2.000",
            },
            "total": {
                "emoneyprice": "29.500",
            },
        }
        parsed = normalize_cord_prediction(raw)

        self.assertEqual(len(parsed.items), 2)
        self.assertEqual(parsed.total, 29500.0)
        self.assertEqual(parsed.totalSource, "computed_from_subtotal")
        self.assertEqual(parsed.discount, 2000.0)
        self.assertEqual(parsed.payment.method, "emoney")
        self.assertEqual(parsed.payment.paidAmount, 29500.0)

    def test_fallback_from_items(self) -> None:
        raw = {
            "menu": [
                {"nm": "Roti Bakar", "price": "15.000"},
                {"nm": "Air Mineral", "price": "5.000"},
            ],
            "total": {"creditcardprice": "20.000"},
        }
        parsed = normalize_cord_prediction(raw)

        self.assertEqual(parsed.total, 20000.0)
        self.assertEqual(parsed.totalSource, "computed_from_items")
        self.assertEqual(parsed.payment.method, "card")

    def test_amount_mismatch_warning(self) -> None:
        raw = {
            "menu": [
                {"nm": "Item A", "price": "10.000"},
                {"nm": "Item B", "price": "15.000"},
            ],
            "total": {"total_price": "40.000"},
        }
        parsed = normalize_cord_prediction(raw)
        codes = [warning.code for warning in parsed.warnings]
        self.assertIn("AMOUNT_MISMATCH", codes)

    def test_empty_prediction_warnings(self) -> None:
        parsed = normalize_cord_prediction({})
        self.assertEqual(parsed.items, [])
        self.assertIsNone(parsed.total)
        self.assertEqual(parsed.totalSource, "none")
        codes = {warning.code for warning in parsed.warnings}
        self.assertEqual(codes, {"NO_ITEMS_DETECTED", "MISSING_TOTAL"})


if __name__ == "__main__":
    unittest.main()
