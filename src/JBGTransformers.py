"""Fitted input converters and label encoders used by every JBG pipeline.

Lightweight by design (302v): no torch, skorch, scikeras or TensorFlow here.
"""
import Helpers
from JBGModelCompatibility import pandas_dtype_family
import langdetect
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted
from stop_words import get_stop_words


""" TRANSFORM """
class LongLabelEncoder(LabelEncoder):
    """ Handles the case of Long integer class labels """

    def __init__(self):
        super().__init__()
        
    def fit(self, X):
        return super().fit(X)

    def transform(self, X):
        return super().transform(X).astype(np.int64)
        
    def inverse_transform(self, X): 
        return super().inverse_transform(X.astype(int))
    

DATE_FEATURE_SUFFIXES = ("year", "month_sin", "month_cos", "weekday_sin", "weekday_cos", "missing")


def _parse_dates(values: pd.Series) -> pd.Series:
    """298h: ISO dates (YYYY-MM-DD, optionally with a time) as timestamps; any
    other value, and a missing one, becomes NaT."""
    text = values.astype(str).str.strip()
    try:
        parsed = pd.to_datetime(text, errors="coerce", format="ISO8601")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(text, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _date_features(values: pd.Series, column: str, fill_year: float) -> pd.DataFrame:
    """298h: a date as features every model type can use: the year as a number
    (trends), month and weekday as points on a circle (December lies next to
    January, Sunday next to Monday), and whether the date was missing. A missing
    date takes the training median year and the circle's centre."""
    parsed = _parse_dates(values)
    missing = parsed.isna()
    month = 2 * np.pi * (parsed.dt.month - 1) / 12
    weekday = 2 * np.pi * parsed.dt.weekday / 7
    frame = pd.DataFrame({
        f"{column}_year": parsed.dt.year.astype(float).where(~missing, fill_year),
        f"{column}_month_sin": np.sin(month).where(~missing, 0.0),
        f"{column}_month_cos": np.cos(month).where(~missing, 0.0),
        f"{column}_weekday_sin": np.sin(weekday).where(~missing, 0.0),
        f"{column}_weekday_cos": np.cos(weekday).where(~missing, 0.0),
        f"{column}_missing": missing.astype(float),
    }, index=values.index)
    return frame.astype(float)


def _converter_dates(converter) -> list:
    """298h: a converter's date columns. Converters saved before 298h (and
    stand-ins for them) have none."""
    return list(getattr(converter, "date_columns_", None) or [])


class TextDataToNumbersConverter(TransformerMixin, BaseEstimator):

    STANDARD_LANGUAGE = 'sv'
    LIMIT_IS_CATEGORICAL = 30

    # Create new instance of converter object
    def __init__(self, text_columns: list[str] = None, category_columns: list[str] = None, \
        limit_categorize: int = LIMIT_IS_CATEGORICAL, language: str = STANDARD_LANGUAGE, \
        stop_words: bool = True, df: float = 1.0, ngram_range: tuple = (1,1), use_encryption: bool = True, \
        use_categorization: bool = True, date_columns: list[str] = None ):
                
        # Take care of input
        if text_columns:
            self.text_columns_ = text_columns.copy()
        else:
            self.text_columns_ = []
        if category_columns:
            self.category_columns_ = category_columns.copy()
        else:
            self.category_columns_ = []
        # 298h: date predictors become year, month and weekday features. They are
        # never text: a column named both ways is a date. None/empty: unchanged.
        self.date_columns_ = list(date_columns or [])
        self.configured_date_columns_ = tuple(date_columns or ())
        self.text_columns_ = [c for c in self.text_columns_ if c not in self.date_columns_]
        self.category_columns_ = [c for c in self.category_columns_ if c not in self.date_columns_]
        # Preserve requested representation settings separately from fitted state.
        # Auto-categorization mutates text_columns_/category_columns_ during fit.
        self.configured_text_columns_ = tuple(text_columns or ())
        self.configured_category_columns_ = tuple(category_columns or ())
        self.limit_categorize_ = limit_categorize
        self.language_ = language
        self.stop_words_ = stop_words
        self.df_ = df
        self.use_encryption_ = use_encryption
        self.ngram_range_ = ngram_range
        self.use_categorization_ = use_categorization

        # Internal transforms for conversion (placeholders)
        self.tfidvectorizer_ = None
        self.ordinalencoder_ = None
        
        return None
        
    # Fit converter to data
    def fit(self, X: pd.DataFrame):
        # Persist the raw input schema with the fitted converter. Current model
        # artifacts require this metadata and reject converters that predate it.
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Text converter expects a pandas DataFrame during fit.")
        if not X.columns.is_unique:
            raise ValueError("Training features contain duplicate column names.")
        self.input_feature_columns_ = tuple(X.columns)
        self.input_feature_type_families_ = {
            str(column): pandas_dtype_family(X[column].dtype) for column in X.columns
        }

        # 298h: the year that stands in for a missing date (the training median).
        self.date_fill_year_ = {}
        for column in _converter_dates(self):
            years = _parse_dates(X[column]).dt.year.dropna()
            self.date_fill_year_[column] = float(years.median()) if len(years) else 0.0

        if self.text_columns_:
        
            # Investigate language option
            if not self.language_:
                try:
                    self.language_ = langdetect.detect(' '.join(X))
                except Exception as e:
                    self.language_ = TextDataToNumbersConverter.STANDARD_LANGUAGE  
            
            # Handle stop words option
            if self.stop_words_:
                the_stop_words = self._get_stop_words()
            else:
                the_stop_words = None

            # Find out what text columns in text list that are categorical and separate them into
            # list of categories
            if self.use_categorization_:
                for column in self.text_columns_:
                    if column not in self.category_columns_ and self._is_categorical_column(X, column):
                        self.category_columns_.append(column)
            if self.category_columns_:
                self.text_columns_ = [col for col in self.text_columns_ if col not in self.category_columns_]

        # Prepare data for transform
        if self.text_columns_ or self.category_columns_:
            X_document, X_category = self._separate_and_encrypt_input_data(X)

        # Depending on the division of columns, create conversion objects using fit.
        if self.text_columns_:
            self.tfidvectorizer_ = TfidfVectorizer(stop_words=the_stop_words, ngram_range=self.ngram_range_ ,
                                                   max_df=self.df_).fit(X_document)
        if self.category_columns_:
            self.ordinalencoder_ = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(X_category)

    def transform(self, X: pd.DataFrame):

        check_is_fitted(self)
        # Fail before vectorization or prediction if an SQL query has changed
        # the input schema. Reorder compatible columns deterministically.
        expected = getattr(self, "input_feature_columns_", None)
        if not expected:
            raise ValueError(
                "Fitted converter lacks the current input feature schema. "
                "Retrain and save a new model with the current JBG version."
            )
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Prediction features must be a pandas DataFrame.")
        if not X.columns.is_unique:
            raise ValueError("Prediction features contain duplicate column names.")
        missing = [name for name in expected if name not in X.columns]
        unexpected = [name for name in X.columns if name not in expected]
        if missing or unexpected:
            raise ValueError(
                "Saved-model feature schema mismatch: "
                f"missing={missing!r}; unexpected={unexpected!r}. "
                "Use the same input columns as during training."
            )
        X = X.loc[:, list(expected)]
        expected_families = getattr(self, "input_feature_type_families_", None)
        if not expected_families:
            raise ValueError(
                "Fitted converter lacks the current input feature type schema. "
                "Retrain and save a new model with the current JBG version."
            )
        mismatched = [
            name for name in expected
            if expected_families.get(str(name)) != pandas_dtype_family(X[name].dtype)
        ]
        if mismatched:
            raise ValueError(
                "Saved-model feature type mismatch: "
                f"{len(mismatched)} input column(s) changed dtype family since training."
            )

        # Prepare placeholders for converted data (are dropped silently in concat below if None)
        X_document = None
        X_category = None

        # Prepare data for transform
        if self.text_columns_ or self.category_columns_:
            X_document, X_category = self._separate_and_encrypt_input_data(X)

        # Depending on the division of columns, transform text and categories. Add new columns names.
        if self.text_columns_:
            X_document = pd.DataFrame.sparse.from_spmatrix(self.tfidvectorizer_.transform(X_document), \
                columns = self.tfidvectorizer_.get_feature_names_out(), index=X.index)
        if self.category_columns_:
            X_category = pd.DataFrame(self.ordinalencoder_.transform(X_category), \
                columns = self.ordinalencoder_.get_feature_names_out(), index=X.index)

        # 298h: date columns are replaced by their derived features. Read inline:
        # converters saved before 298h have no date columns (and this method
        # must run with only pandas at hand, see tests/test_saved_model_schema_162).
        dates = list(getattr(self, "date_columns_", None) or [])
        X_dates = None
        if dates:
            X_dates = pd.concat([_date_features(X[column], column,
                                                self.date_fill_year_.get(column, 0.0))
                                 for column in dates], axis=1)
            X = X.drop(dates, axis=1)

        # Remove text and category columns from X and put conversion result there instead.
        # Concatenate matrices and column names. Any Nones are dropped silently as long as X is not None.
        if self.text_columns_ or self.category_columns_:
            X = X.drop(self.text_columns_ + self.category_columns_, axis=1)
        
        X = pd.concat([X, X_dates, X_category, X_document], axis=1, ignore_index=False)

        return X
    
    # Do we really need this?
    def fit_transform(self, X: pd.DataFrame):
        self.fit(X)
        return self.transform(X)
    
    # Some help functions below
    def _dates(self) -> list:
        return _converter_dates(self)

    def _is_categorical_column(self, X: pd.DataFrame, column: str) -> bool:
        if X is None or column not in X.columns:
            return False

        return X[column].nunique(dropna=True) <= self.limit_categorize_

    def _separate_and_encrypt_input_data(self, X: pd.DataFrame):
         
        # Separate text data from categorical data and collapse text data into one "document" column
        if self.text_columns_:
            X_document = X[self.text_columns_].astype(str).agg(' '.join, axis=1)
        else:
            X_document = None
        if self.category_columns_:
            X_category = X[self.category_columns_].astype(str)
        else:
            X_category = None

        # Use encryption on document part if set
        if X_document is not None and self.use_encryption_:
            X_document = Helpers.do_hex_base64_encode_on_data(X_document)

        return X_document, X_category

    def _get_stop_words(self):

        the_stop_words = get_stop_words(self.language_)
        
        # Use encrypton of stop words if set
        if self.use_encryption_:
            for word in the_stop_words:
                word = Helpers.cipher_encode_string(str(word))

        return the_stop_words
    


# 302v: the neural-network estimators live in JBGNeuralEstimators, so that
# importing this module (every pipeline uses its converter) does not load
# torch, skorch, scikeras or TensorFlow. Models saved before 302v name these
# classes here; resolve them on first use so that they still unpickle.
_MOVED_TO_NEURAL_ESTIMATORS = ("BaseNeuralNetClassifier", "NNClassifier3PL", "MLPKerasClassifier")


def __getattr__(name):
    if name in _MOVED_TO_NEURAL_ESTIMATORS:
        import JBGNeuralEstimators
        return getattr(JBGNeuralEstimators, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
