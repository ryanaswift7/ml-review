import pytest 

from linear_regression.normal_equation import lin_reg_normal_eq

lin_reg_implementations = [
    lin_reg_normal_eq,

]

@pytest.fixture(params=lin_reg_implementations, ids=lambda func: func.__name__)
def lin_reg(request):
    return request.param

class TestLinReg:

    def test_simple_linear_regression(self, lin_reg):
        """
        Tests: y = 1 + 2x
        Expected: [bias, coeff1] = [1.0, 2.0]
        """
        X = [[1], [2], [3]]
        y = [3, 5, 7]
        expected_theta = [1.0, 2.0]
        
        calculated_theta = lin_reg(X, y)
        
        assert calculated_theta == pytest.approx(expected_theta, abs=0.01)

    def test_multi_feature_regression(self, lin_reg):
        """
        Tests: y = 2 + 3*x1 + 4*x2
        Expected: [bias, coeff1, coeff2] = [2.0, 3.0, 4.0]        
        """
        X = [[1, 2], [1, 3], [4, 1], [5, 1]]
        
        # y = 2 + 3*x1 + 4*x2
        y = [13, 17, 18, 21]
        
        expected_theta = [2.0, 3.0, 4.0]
        
        calculated_theta = lin_reg(X, y)
        
        assert calculated_theta == pytest.approx(expected_theta, abs=0.01)

    def test_no_slope_horizontal_line(self, lin_reg):
        """
        Tests: y = 5
        Expected: [bias, coeff1] = [5.0, 0.0]
        """
        X = [[1], [2], [3], [4]]
        y = [5, 5, 5, 5]
        expected_theta = [5.0, 0.0]
        
        calculated_theta = lin_reg(X, y)
        
        assert calculated_theta == pytest.approx(expected_theta, abs=0.01)