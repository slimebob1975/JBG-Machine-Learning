from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Protocol
import copy
import smtplib
import json
import pandas as pd

from imblearn.pipeline import Pipeline

from JBGExceptions import PredictionsException, ModelException, DatasetException, ConfigException
from JBGHandler import JBGHandler
import Helpers
from JBGFeatureImportance import compute_feature_importance
from JBGLogPrivacy import sensitive_log_data_enabled

class Logger(Protocol):
    """ Hides implementation """
    def initiate_progress(self, number_of_tasks: int):
        """ Initiate the progress counter """

    def print_progress(self, message: str = None, percent: float = None) -> None:
        """Printing progress"""

    def update_progress(self, percent: float = None, message: str = None) -> float:
        """ Tracks the progress through the run """

    def print_unformatted(self, *args) -> None:
        """ Prints without info: """

    def abort_cleanly(self, message: str) -> None:
        """ Exits the process """

    def print_formatted_info(self, message: str) -> None:
        """ Printing info with """
    
    def print_info(self, *args) -> None:
        """printing info"""

    def print_error(self, *args) -> None:
        """ Printing error """
    
    def print_code(self, title: str, code: str) -> None:
        """ Prints out a text with a (in output) code-tagged end """

    def print_prediction_results(self, results: dict) -> None:
        """ Prints a nicely formatted query and the number of rows """
    
    def print_prediction_info(self, predictions: dict, rates: tuple = None) -> None:
        """ Info before trying to save predictions """
    
    def print_task_header(self, title: str) -> None:
        """ Prints an h2 for each task"""


class DataLayer(Protocol):
    """To avoid the issue of circular imports, we use Protocols with the defined functions/properties"""
    def get_dataset(self, num_rows: int = None) -> list:
        """ Gets the needed data from the database """

class Config(Protocol):
    """ Hides implementation"""
    def get_text_column_names(self) -> list[str]:
        """ Gets the specified text columns"""
    
    def should_train(self) -> bool:
        """ Returns if this is a training config """

    def should_predict(self) -> bool:
        """ Returns if this is a prediction config """

    def should_display_mispredicted(self) -> bool:
        """ Returns if this is a misprediction config """

    def should_calculate_dark_numbers(self) -> bool:
        """ Returns whether Dark Number estimation is enabled """

    def get_dark_number_calculation_type(self) -> str:
        """ Returns the selected Dark Number calculator type """

    def get_model_filename(self, pwd: Path = None) -> str:
        """ Set the filename based on prediction or training """

    def get_output_filepath(self, type: str, pwd: Path = None) -> str:
        """ Simplifies the path/names of output files """

    def get_model_filename(self, pwd: Path = None) -> str:
        """ Set the name and path of the model file
            The second parameter allows for injecting the path for reliable testing
        """


def send_email(mail_config, logger: Logger, subject: str, text_body: str, html_body: str) -> bool:
    """Send a multipart completion email using the configured SMTP settings."""
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "no-reply@jbg.se"

    recipients = getattr(mail_config, "notification_email", None)
    if isinstance(recipients, (list, tuple)):
        dest = list(recipients)
    elif recipients is None:
        dest = []
    else:
        dest = [recipients]

    configured_dest = [
        str(recipient).strip()
        for recipient in dest
        if recipient is not None and str(recipient).strip()
    ]
    if not configured_dest:
        logger.print_info(
            "Completion email skipped: no notification recipient is configured. "
            "Set DEFAULT_NOTIFICATION_EMAIL to enable completion notifications."
        )
        return False

    valid_dest = [recipient for recipient in configured_dest if Helpers.is_valid_email(recipient)]
    if not valid_dest:
        logger.print_info(
            "Completion email skipped: the configured notification recipient is invalid. "
            "Check DEFAULT_NOTIFICATION_EMAIL."
        )
        return False

    host = str(getattr(mail_config, "smtp_server", "") or "").strip()
    if not host:
        logger.print_info(
            "Completion email skipped: no SMTP server is configured. "
            "Set DEFAULT_SMTP_SERVER to enable completion notifications."
        )
        return False

    msg["To"] = ", ".join(valid_dest)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        port = getattr(mail_config, "smtp_port", 25)
        use_starttls = getattr(mail_config, "use_starttls", port in (587,))
        username = getattr(mail_config, "username", None)
        password = getattr(mail_config, "password", None)

        with smtplib.SMTP(host, port) as smtp:
            smtp.ehlo()
            if use_starttls:
                smtp.starttls()
                smtp.ehlo()
            if username and password:
                smtp.login(username, password)
            smtp.send_message(msg)
    except Exception as ex:
        logger.print_info("Error sending completion mail:", str(ex))
        return False

    return True

@dataclass
class TaskRunner:
    """ Runs the tasks of the classification"""
    datalayer: DataLayer
    config: Config
    logger: Logger
    handler: JBGHandler
    regression_suite: bool = False
    
    def run(self, tasks: list):
        """
            Runs through a list of tasks (defined by function-name string).
            Each function returns a dict:
                - "print": string, gets printed using print_formatted_info
                - "early_exit": boolean, returns early if True
                - "progress": string, updates progress with this message
                - Other keys as used by the following task
        """
        source_kind = getattr(getattr(self.config, "data_source", None), "kind", "sql")
        if source_kind == "csv":
            # CSV-specific authorization belongs at the I/O boundary, not in
            # the shared training, evaluation or prediction engine.
            from Storage.CSVDataLayer import validate_csv_execution
            validate_csv_execution(self.datalayer, self.handler, self.config,
                                   tasks, self.regression_suite, globals().get("get_tasks"))
        elif source_kind != "sql":
            raise ValueError("Unsupported task runner data source")

        number_of_tasks = len(tasks)
        self.logger.initiate_progress(number_of_tasks=number_of_tasks)
        
        self.dh = self.handler.get_handler("dataset")
        self.mh = self.handler.get_handler("model")
        self.ph = self.handler.get_handler("predictions")
        
        params = {}
        early_exit = False
        for function_name in tasks:
            # Optional, transport-neutral stage observation. Legacy loggers do not
            # implement this hook and retain exactly their previous behaviour.
            record_stage = getattr(self.logger, "record_task_stage", None)
            if callable(record_stage):
                record_stage(function_name)
            func = getattr(self, function_name + "__task")
            try:
                params = func(**params)
                printable = params.pop("print", None)
                if printable is not None:
                    self.logger.print_formatted_info(printable)

                early_exit = params.pop("early_exit", False)
                if early_exit:
                    break

            except Exception as e:
                self.logger.abort_cleanly(str(e))
                # For CSV, abort_cleanly may only report the error.  Never
                # dispatch later tasks (or publish results) after a failure.
                if source_kind == "csv":
                    raise

            progress_message = params.pop("progress", None)

            self.logger.update_progress(message=progress_message)

        return early_exit

    def load_model__task(self) -> dict:
        """ Load the appropriate model """
        self.logger.print_task_header(title="Loading model")
        # Print out what mode we use: training a new model or not
        if self.config.should_train():
            self.mh.load_model()
            return {"print": "We will train our ml model"}
        
        #if self.config.should_predict():

        model_path = self.config.get_model_filename()
        if os.path.exists(model_path):
            
            self.mh.load_model(model_path)
            if self.mh.model is None:
                raise ModelException(f"Could not load trained model from {model_path}")

            return {"print": "We will reload and use old model"}
        
        raise ModelException(f"No trained model exists at {model_path}")
        
    
    def fetch_data__task(self) -> dict:
        """ 
        Fetches the dataset from the database, and if there is none calls for an early exit
        """
        self.logger.print_task_header(title="Fetching data")
        # The source-specific adapter validates its own rows. This task uses
        # the same read contract for SQL and CSV (including pinned snapshots).
        data = self.datalayer.get_dataset()
        source_kind = getattr(getattr(self.config, "data_source", None), "kind", "sql")
        if data is None or (source_kind == "csv" and len(data) == 0):
            return {"early_exit": True}

        return {"data": data}


    def load_dataset__task(self, data: list) -> dict:
        """ Validates the data and loads it into the datset handler """
        self.logger.print_task_header(title="Loading dataset")
        try:
            self.dh.load_data(data)
        except Exception as e:
            raise DatasetException(f"Processing dataset failed: {e}")

        return {}

    
    def separate_dataset__task(self) -> dict:
        """ 
            Separates the known from unknown data, and splits into training/test sets
        """
        self.logger.print_task_header(title="Separate dataset into known and unknown")
        # Separate data with know classifications from data with unknown class
        self.dh.separate_dataset()
        
        # Split data in training and test sets
        self.dh.split_dataset_for_training_and_validation()

        return {}

    
    def convert_to_numbers__task(self) -> dict:
        """ Text and categorical variables must be converted to numbers """
        self.logger.print_task_header(title="Convert text to numbers")
        
        self.logger.print_progress(message="Convert dataset to numbers only")
        
        self.mh.model.update_field(
            field="text_converter",
            value=self.dh.convert_text_and_categorical_features(self.mh.model)
        )

        return {}


    def _add_dark_number_values(self) -> None:
        """301z (asked 2026-11-27): the value of each Dark Number from the
        configured numeric column, added on the right of the Dark Number table
        before it is saved. Never stops the run: a problem is logged and the
        table is saved without values."""
        mode = getattr(self.config, "mode", None)
        column = (getattr(mode, "dark_number_value_column", "") or "").strip()
        if not column or getattr(self.ph, "dark_numbers", None) is None or self.ph.dark_numbers.empty:
            return
        try:
            import pandas as pd
            from JBGDarkNumberValue import add_values
            raw = getattr(self.dh, "dataset", None)
            if raw is not None and column in raw:
                given = raw[column]
            elif bool(getattr(mode, "use_metas", False)) and hasattr(self.datalayer, "read_columns"):
                # 302b (asked 2026-11-27): with "Pass on metadata", a column the
                # model does not use (an ignored column) is read for the value
                # alone, matched to the rows by their ID as the dataset's keys are.
                id_column = self.config.get_id_column_name()
                read = pd.DataFrame(self.datalayer.read_columns([id_column, column]),
                                    columns=[id_column, column])
                _, read_keys = self.dh.split_keys_from_dataset(read, id_column)
                given = self.dh.keys.map(dict(zip(read_keys, read[column])))
            else:
                self.logger.print_warning(
                    f"Dark Number value: the column {column} is not one of the model's columns; "
                    "turn on Pass on metadata to use it. No value is estimated.")
                return
            from JBGDarkNumberValue import numbers_from
            numbers = numbers_from(given)
            if numbers.notna().sum() < 0.5 * given.notna().sum():
                self.logger.print_warning(f"Dark Number value: the column {column} is not numeric; "
                                          "no value is estimated.")
                return
            self.__dict__["_dark_value_numbers"] = numbers                    # 303w: per category too
            self.ph.dark_numbers = add_values(
                self.ph.dark_numbers,
                probabilities=self.ph.__dict__.get("dark_number_class_probabilities") or {},
                labels=self.dh.Y, values=numbers,
                method=getattr(mode, "dark_number_value_method", "sum"),
                selection=getattr(mode, "dark_number_value_selection", "uniform"),
                sample_rows=getattr(mode, "dark_number_value_sample_rows", None),
                iterations=int(getattr(mode, "dark_number_value_iterations", 1000)),
                random_state=int(getattr(mode, "random_state", None) or 42),
                counted=float(getattr(mode, "dark_number_value_counted", 100.0)))     # 303t
            self.logger.print_info(f"Dark Number value estimated from {column}.")
        except Exception as error:
            self.logger.print_warning(f"Dark Number value could not be estimated: "
                                      f"{type(error).__name__}: {error}")

    def _dark_value_options(self) -> dict:
        """301z, 303t: how the Dark Number value is found (303w: shared by the
        common estimate and the categories')."""
        mode = getattr(self.config, "mode", None)
        return {"method": getattr(mode, "dark_number_value_method", "sum"),
                "selection": getattr(mode, "dark_number_value_selection", "uniform"),
                "sample_rows": getattr(mode, "dark_number_value_sample_rows", None),
                "iterations": int(getattr(mode, "dark_number_value_iterations", 1000)),
                "random_state": int(getattr(mode, "random_state", None) or 42),
                "counted": float(getattr(mode, "dark_number_value_counted", 100.0))}

    def _row_column(self, column: str):
        """303w: a column of the training rows, aligned to them, also one the
        model does not use (with "Pass on metadata", read by the rows' IDs as
        for the value column, 302b). None, with a warning, when it is not there."""
        import pandas as pd
        raw = getattr(self.dh, "dataset", None)
        if raw is not None and column in raw:
            return raw[column].reindex(self.dh.Y.index)
        mode = getattr(self.config, "mode", None)
        if bool(getattr(mode, "use_metas", False)) and hasattr(self.datalayer, "read_columns"):
            id_column = self.config.get_id_column_name()
            read = pd.DataFrame(self.datalayer.read_columns([id_column, column]),
                                columns=[id_column, column])
            _, read_keys = self.dh.split_keys_from_dataset(read, id_column)
            return pd.Series(list(self.dh.keys.map(dict(zip(read_keys, read[column])))),
                             index=self.dh.Y.index)
        self.logger.print_warning(
            "Dark Numbers per category: the stratification column is not one of the model's "
            "columns; turn on Pass on metadata to use it. No categories are computed.")
        return None

    def _add_dark_number_strata(self, cross_trained_model, trained_model, calculation_type) -> None:
        """303w (asked 2026-12-12): with "Compute a weighted average by
        stratifying over" set, the Dark Numbers of each category on its own,
        from temporary models with the common run's pipeline and hyperparameters
        (JBGDarkNumberStrata). The common result is kept as it was computed and
        saved. Never stops the run: a category that fails is reported as failed.
        Category names stay in the run's own files, never in the log."""
        mode = getattr(self.config, "mode", None)
        column = (getattr(mode, "dark_number_stratify_by", "") or "").strip()
        if not column or self.regression_suite:
            return
        import JBGDarkNumberStrata as strata_file
        try:
            labels = self._row_column(column)
        except Exception as error:
            self.logger.print_warning(f"Dark Numbers per category: the stratification column "
                                      f"could not be read ({type(error).__name__}).")
            return
        if labels is None:
            return
        groups = strata_file.stratum_groups(labels)
        if not 2 <= len(groups) <= strata_file.MAX_STRATA:
            self.logger.print_warning(
                f"Dark Numbers per category: the stratification column has {len(groups)} "
                f"categories; between 2 and {strata_file.MAX_STRATA} are needed. "
                "No categories are computed.")
            return
        ph = self.ph
        saved = {key: value for key, value in ph.__dict__.items() if "dark_numb" in key}
        total_rows = len(self.dh.Y)
        results = []
        try:
            for number, (name, index) in enumerate(groups, start=1):
                self.logger.print_progress(
                    message=f"Dark numbers, category {number} of {len(groups)}")
                for key in [key for key in ph.__dict__ if "dark_numb" in key]:
                    del ph.__dict__[key]                  # every category starts afresh
                ph.dark_numbers = ph.dark_numb_conf_matrix = None
                ph.__dict__["_dark_number_stratum"] = (number, len(groups))
                entry = {"category": name, "rows": len(index),
                         "weight": len(index) / total_rows if total_rows else 0.0}
                try:
                    entry.update(self._dark_numbers_of_stratum(
                        index, cross_trained_model, trained_model, calculation_type))
                except Exception as error:
                    entry.update(status="failed", reason=type(error).__name__, table=None)
                    self.logger.print_warning(
                        f"Dark Numbers per category: category {number} of {len(groups)} "
                        f"failed ({type(error).__name__}).")
                if entry.get("status") != "ok":
                    entry["weight"] = 0.0                 # 303x: left out of the average
                results.append(entry)
        finally:
            for key in [key for key in ph.__dict__ if "dark_numb" in key]:
                del ph.__dict__[key]
            ph.__dict__.update(saved)
        weighted_values = None
        try:
            weighted_values = self._weighted_dark_number_values(results)       # 303z
        except Exception as error:
            self.logger.print_warning(f"Dark Numbers per category: the weighted value could not "
                                      f"be found on all rows ({type(error).__name__}).")
        try:
            path = strata_file.write(
                strata_file.strata_path(self.config.get_output_filepath("dark_numbers")),
                column=column, value_method=getattr(mode, "dark_number_value_method", "sum"),
                strata=results, weighted_values=weighted_values)
        except Exception as error:
            self.logger.print_warning(f"Dark Numbers per category could not be saved "
                                      f"({type(error).__name__}).")
            return
        done = sum(1 for entry in results if entry.get("status") == "ok")
        self.logger.print_info(f"Dark Numbers per category: {done} of {len(results)} "
                               f"categories are in the weighted average, "
                               f"{len(results) - done} left out ({path.name}).")

    def _weighted_dark_number_values(self, results: list):
        """303z (asked 2026-12-16): the value of the weighted Dark Numbers on ALL
        rows, found the same way as the common value (the same register, value
        column, selection, method and counted share, with the common model's
        probabilities), with each estimate's weighted D in place of the common
        D. None without a value column or a common table."""
        import JBGDarkNumberStrata as strata_file
        numbers = self.__dict__.get("_dark_value_numbers")
        table = getattr(self.ph, "dark_numbers", None)
        if numbers is None or table is None or table.empty:
            return None
        kept = [{"weight": entry.get("rows") or 0,
                 "summary": strata_file.summary(entry.get("table") or [])}
                for entry in results if entry.get("status") == "ok"]
        average = strata_file.weighted(kept, getattr(getattr(self.config, "mode", None),
                                                     "dark_number_value_method", "sum"))
        from JBGDarkNumberValue import add_values
        valued = add_values(strata_file.with_weighted_d(table, average), labels=self.dh.Y,
                            values=numbers,
                            probabilities=self.ph.__dict__.get("dark_number_class_probabilities") or {},
                            **self._dark_value_options())
        return strata_file.weighted_value_records(valued)

    def _dark_numbers_of_stratum(self, index, cross_trained_model, trained_model,
                                 calculation_type) -> dict:
        """303w: one category's Dark Number table, from temporary models trained
        on its rows of the common split (training part for the cross-trained
        model, all its rows for the retrained one)."""
        from JBGDarkNumberStrata import matrix_records, table_records
        Y, X = self.dh.Y, self.dh.X
        rows = Y.index.isin(index)
        X_s, Y_s = X[rows], Y[rows]
        training = self.dh.Y_train.index.isin(index)
        X_tr, Y_tr = self.dh.X_train[training], self.dh.Y_train[training]
        X_te = Y_te = None
        if self.dh.Y_validation is not None:
            testing = self.dh.Y_validation.index.isin(index)
            if testing.any():
                X_te, Y_te = self.dh.X_validation[testing], self.dh.Y_validation[testing]
        target = self.config.get_dark_number_target() or None
        if target and not (Y_s.astype(str) == str(target)).any():
            return {"status": "undefined", "reason": "no_target", "table": None}
        if Y_tr.nunique() < 2 or Y_s.nunique() < 2:
            return {"status": "undefined", "reason": "one_class", "table": None}
        # 303x: enough known positives for the correction folds, before training.
        from JBGDarkNumberStrata import c_problem, min_positives
        from JBGDarkNumbers import DarkNumberCalculator
        flip = getattr(self.config, "get_dark_number_flip_fraction", None)
        flip = flip() if callable(flip) else getattr(getattr(self.config, "mode", None),
                                                      "dark_number_flip_fraction", 0.2)
        needed = min_positives(float(flip or 0.2), DarkNumberCalculator.FLIP_TEST_FOLDS)
        targets = [target] if target else sorted(Y_tr.astype(str).unique())
        positives = min(int((Y_tr.astype(str) == str(label)).sum()) for label in targets)
        if positives < needed:
            return {"status": "excluded", "reason": "few_positives", "table": None,
                    "details": {"positives": positives, "needed": needed}}
        cross_trained = self.ph.fit_temporary_copy(cross_trained_model, X_tr, Y_tr)
        retrained = self.ph.fit_temporary_copy(trained_model, X_s, Y_s)
        compute = getattr(self.ph, "get_dark_numbers_with_standard_estimator",
                          self.ph.get_dark_numbers)
        compute(X=X_s, Y=Y_s, type=calculation_type,
                models=[cross_trained, retrained],
                model_names=["Cross-trained model", "Retrained model"],
                X_validation=X_te, Y_validation=Y_te,
                X_cv_training=X_tr, Y_cv_training=Y_tr, target_class=target)
        table = self.ph.dark_numbers
        numbers = self.__dict__.get("_dark_value_numbers")
        if numbers is not None and table is not None and not table.empty:
            from JBGDarkNumberValue import add_values
            table = add_values(table, labels=Y_s, values=numbers,
                               probabilities=self.ph.__dict__.get("dark_number_class_probabilities") or {},
                               **self._dark_value_options())
        if table is None or table.empty:
            return {"status": "failed", "reason": "failed", "table": None}
        records = table_records(table)
        matrix = matrix_records(getattr(self.ph, "dark_numb_conf_matrix", None))   # 303y
        problem = c_problem(records)                                     # 303x
        if problem:
            return {"status": "excluded", "reason": problem[0], "details": problem[1],
                    "table": records, "matrix": matrix}
        return {"status": "ok", "reason": "", "table": records, "matrix": matrix}

    def train_model__task(self) -> dict:
        """ 
            Check algorithms for best model and train that model. 
            K-value should be 10 or below.
            Or just use the model previously trained.
        """
        self.logger.print_task_header(title="Train model")
        try:                                                    # 301a: the share sliders
            from JBGSampling import share_notes
            for note in share_notes(self.config.mode, self.dh.Y):
                self.logger.print_warning(note)
        except Exception:
            pass
        
        # NOTICE: This major task uses another progressbar share inside DatasetHandler.spot_check_machine_learning_models,
        # so the number of progress bar shares will be the total number of "Major task":s + 1.
        try:
            output_filename = self.config.get_output_filepath("cross_validation")
            self.logger.print_progress(message="Check and train algorithms for best model")
            
            self.mh.train_model(self.dh, output_filename)
            self.logger.print_code("Cross validation results filepath", \
                                   Helpers.create_download_link(output_filename, title = ""))
            self.mh.save_model_to_file(self.mh.handler.config.get_model_filename())
            from JBGPipelineDescription import write as write_pipeline          # 301v
            write_pipeline(self.config, self.mh.model.pipeline)
            summary = getattr(self.mh, "_last_spot_check_summary", None)
            if summary:
                # Repeat after final training/save; the original table may have been lost
                # to an earlier transient Voilà output event.
                self.logger.print_info("Final model-selection recap:\nSelected pipeline:" +
                                       summary.split("\nSelected pipeline:", 1)[-1])
        except Exception as e:
            raise Exception(f"Training or saving model failed: {e}")

        return {"progress": f"Best model is: ({self.mh.model.get_name()}) with number of features: {self.config.get_num_selected_features()}"}
        

    def evaluate_model__task(self) -> dict:
        """ Evaluate trained model on know testdata """
        self.logger.print_task_header(title="Evaluate trained model")
        if self.dh.X_validation.shape[0] > 0:
            self.logger.print_progress(message="Make predictions on known testdata")
            
            self.ph.make_predictions(self.mh.model.pipeline, self.dh.X_validation, self.dh.classes, self.dh.Y_validation)
            
            self.ph.report_results(self.dh.Y_validation)
            
            return {}
        else:
            raise ConfigException("Test size set too low")
        

    def retrain_model__task(self) -> dict:
        """ RETRAIN the best model on whole dataset with known classification """
        self.logger.print_task_header(title="Retraining model")
        self.logger.print_progress(message="Retrain model on whole dataset")
        
        filename = self.config.get_model_filename()
        cross_trained_model = self.mh.load_pipeline_from_file(filename, init_dh=self.dh)
        if cross_trained_model is None:
            source_kind = getattr(getattr(self.config, "data_source", None), "kind", "sql")
            if source_kind == "csv":
                # A saved CSV checkpoint must be readable before full-data retraining.
                # Never silently turn a broken persistence roundtrip into success.
                raise ModelException("CSV training checkpoint could not be reloaded; retraining aborted")
            self.handler.logger.print_warning(f"Could not load model for retraining from file: {filename}. Using previoulsy trained model as fallback.")
            cross_trained_model = self.mh.model.pipeline
        trained_model = self.mh.retrain_picked_model(self.mh.model.pipeline, self.dh.X, self.dh.Y)
        # retrain_picked_model deliberately returns a fresh clone. Keep ModelHandler's
        # active pipeline in sync so the persisted artifact is the full-data retrain.
        self.mh.model.pipeline = trained_model
            
        self.mh.save_model_to_file(self.config.get_model_filename())
        from JBGPipelineDescription import write as write_pipeline              # 301v
        write_pipeline(self.config, trained_model)

        return {"cross_trained_model": cross_trained_model, "trained_model": trained_model}

    def feature_importance__task(self) -> dict:
        """Inspect the locked cross-trained model after evaluation and before full-data refit."""
        if not self.config.should_calculate_feature_importance():
            return {}
        self.logger.print_task_header(title="Feature importance on final holdout")
        raw_holdout = getattr(self.dh, "X_validation_original", None)
        if raw_holdout is None:
            self.logger.print_warning("Feature importance unavailable: original-column holdout was not preserved.")
            return {}
        repeats = self.config.get_feature_importance_repeats()
        progress_key = "feature_importance"
        total_scores = 1 + raw_holdout.shape[1] * repeats
        self.logger.print_info(
            f"Feature importance: {raw_holdout.shape[1]} original input columns x {repeats} repeats "
            f"+ 1 baseline = {total_scores} score evaluations on all {len(raw_holdout)} holdout rows. "
            "The fitted converter and pipeline are fixed; no refitting or feature selection is performed."
        )
        self.logger.start_inline_progress(progress_key, "Feature importance", total_scores, "Percent scores evaluated")
        success = False
        try:
            def progress(completed, total):
                self.logger.update_inline_progress(progress_key, completed, "Percent scores evaluated")

            report = compute_feature_importance(
                self.mh.model.pipeline, raw_holdout, self.dh.Y_validation,
                scoring=self.mh._resolve_scoring_mechanism_for_target(self.dh.Y_validation),
                converter=self.mh.model.text_converter, repeats=repeats, progress=progress,
            )
            self.logger.print_info(
                f"Feature importance baseline ({self.config.mode.scoring.full_name}): {report.baseline_score:.6g}; "
                f"analysis took {report.seconds:.2f} s. Positive importance means shuffling decreased "
                "the score; negative values are retained. Std. across repeats is shuffle variation, "
                "not a confidence interval. Correlated inputs can mask each other's importance. "
                "This measures this fitted model's reliance on inputs, not causality."
            )
            summary_path = self.config.get_output_filepath("feature_importance")
            details_path = self.config.get_output_filepath("feature_importance_details")
            details = {
                "Method": "Permutation importance of original input columns",
                "Data scope": "All final holdout rows; evaluated before full-data retraining",
                "Model": self.mh.model.get_name(),
                "Scorer": self.config.mode.scoring.full_name,
                "Baseline score": report.baseline_score,
                "Holdout rows": report.rows,
                "Holdout class counts": json.dumps(
                    {str(label): int(count) for label, count in self.dh.Y_validation.value_counts().items()},
                    ensure_ascii=False,
                ),
                "Original input columns": raw_holdout.shape[1],
                "Converted input features": self.dh.X_validation.shape[1],
                "Repeats": report.repeats,
                "Permutation seed": report.seed,
                "Score evaluations": total_scores,
                "Analysis seconds": report.seconds,
                "Interpretation": "Mean baseline-minus-permuted score; std is repeat variation, not a confidence interval",
                "Limitations": "Model-dependent; correlated inputs can mask importance; not causal or automatic feature selection",
            }
            # Optional structured observation for the durable FastAPI run result.
            # A legacy Voila logger has no hook and retains its existing output.
            record_importance = getattr(self.logger, "record_feature_importance", None)
            if callable(record_importance):
                record_importance(report)
            Helpers.save_matrix_as_csv(report.table, summary_path)
            Helpers.save_matrix_as_csv(pd.DataFrame.from_dict(details, orient="index", columns=["Value"]), details_path)
            self.logger.display_matrix(
                "Feature importance — top 20 original inputs (mean score decrease)",
                report.table.iloc[:20, :4],
                log_matrix=sensitive_log_data_enabled(),
            )
            self.logger.print_code("All feature importance scores and repeats", Helpers.create_download_link(summary_path, title=""))
            self.logger.print_code("Feature importance settings and baseline", Helpers.create_download_link(details_path, title=""))
            success = True
        except Exception as ex:
            self.logger.print_warning(
                f"Optional feature importance analysis failed: {type(ex).__name__}: {ex}. "
                "Continuing the normal training lifecycle."
            )
        finally:
            self.logger.end_inline_progress(progress_key, set_100=success)
            self.dh.X_validation_original = None
        return {}

    
    def display_mispredicted__task(self, cross_trained_model: Pipeline, trained_model: Pipeline) -> dict:
        """Compute reclassification and Dark Numbers as independent training outputs."""
        display_mispredicted = self.config.should_display_mispredicted()
        calculate_dark_numbers = self.regression_suite or self.config.should_calculate_dark_numbers()

        if display_mispredicted:
            self.logger.print_task_header(title="Calculating mispredictions")
            self.logger.print_progress(message="Calculating most mispredicted")

            self.ph.most_mispredicted(
                self.dh.X_original, trained_model, cross_trained_model, self.dh.X, self.dh.Y
            )
            self.ph.evaluate_mispredictions(self.config.get_output_filepath("misplaced"))

        if not calculate_dark_numbers:
            return {}

        if not display_mispredicted:
            self.logger.print_task_header(title="Dark numbers")

        calculation_type = "all" if self.regression_suite else self.config.get_dark_number_calculation_type()
        self.logger.print_progress(message="Get dark numbers")

        # 300y: with logistic regression in place of the algorithm when c cannot
        # be used (handlers without it compute as before).
        compute = getattr(self.ph, "get_dark_numbers_with_standard_estimator",
                          self.ph.get_dark_numbers)
        compute(
            X=self.dh.X,
            Y=self.dh.Y,
            type=calculation_type,
            models=[cross_trained_model, trained_model],
            model_names=["Cross-trained model", "Retrained model"],
            X_validation=self.dh.X_validation,
            Y_validation=self.dh.Y_validation,
            X_cv_training=self.dh.X_train,
            Y_cv_training=self.dh.Y_train,
            target_class=None if self.regression_suite else self.config.get_dark_number_target(),
        )

        self._add_dark_number_values()                                     # 301z
        self.ph.evaluate_dark_numbers(self.config.get_output_filepath("dark_numbers"),
                                      self.config.get_output_filepath("dark_numb_conf_matrix"))
        self._add_dark_number_strata(cross_trained_model, trained_model, calculation_type)   # 303w

        return {}


    def make_predictions__task(self) -> dict:
        """ Make predictions on non-classified dataset: X_unknown -> Y_unknown """
        self.logger.print_task_header(title="Make predictions")
        
        if self.dh.X_prediction is None:
            raise PredictionsException("No data to predict on")
        
        if self.dh.X_prediction.shape[0] > 0:
            self.ph.make_predictions(self.mh.model.pipeline, self.dh.X_prediction, self.dh.classes)
            
            rates = self.ph.get_rates(as_string = False) if self.ph.could_predict_proba else None
            predictions = Helpers.count_value_distr_as_dict(self.ph.predictions.tolist())
            self.logger.print_prediction_info(predictions, rates)
            saved_results = self.handler.save_predictions()
            if (saved_results["error"] is not None):
                self.logger.print_error(f"Saving predictions failed: {saved_results['error']}")
                if getattr(getattr(self.config, "data_source", None), "kind", "sql") == "csv":
                    raise PredictionsException("CSV prediction publication failed")

            else:
                self.logger.print_prediction_results(saved_results["results"])
        else:
            raise PredictionsException("No data to predict on")

        return {}
    
    def send_completetion_email__task(self) -> dict:
        """Build the standard per-run completion email and send it."""
        subject = f"JBG classification for task '{self.config.name}' has completed"
        greeting_text = (
            f'Your last JBG classification task "{self.config.name}" has been completed!\n\n'
            "Sincerely yours,\nJBG\n\n"
        )

        try:
            text_log = self.logger.get_log_output()
        except AttributeError:
            import re
            html = getattr(self.logger, "get_log_output_html", lambda: "")()
            text_log = re.sub(r"<[^>]+>", "", html)

        text_body = greeting_text + (text_log or "")

        html_log = getattr(self.logger, "get_log_output_html", lambda: "")()
        if html_log and not html_log.lstrip().startswith("<"):
            html_log = f"<pre>{html_log}</pre>"

        html_body = f"""\
            <!doctype html>
            <html>
            <head>
                <meta charset="utf-8">
                <style>
                body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; }}
                table {{ border-collapse: collapse; border: 1px solid #ccc; }}
                th, td {{ border: 1px solid #ccc; padding: 4px 6px; }}
                th {{ text-align: center; }}
                td {{ vertical-align: top; }}
                h3 {{ margin: 12px 0 6px; }}
                pre {{ white-space: pre-wrap; }}
                </style>
            </head>
            <body>
                <p>Your last JBG classification task "<strong>{self.config.name}</strong>" has been completed!</p>
                {html_log}
                <p>Sincerely yours,<br>JBG</p>
            </body>
            </html>"""

        send_email(self.config.mail, self.logger, subject, text_body, html_body)
        return {}


def get_tasks(config: Config, regression_suite: bool = False) -> list:
    """ Gets a list of tasks for the given config """
    tasks = [
        "load_model",
        "fetch_data",
        "load_dataset",
        "separate_dataset"
    ]

    # All newly trained model artifacts require a fitted input-schema converter,
    # including numeric-only SQL models. Text-bearing prediction runs still
    # require conversion as before.
    if config.should_train() or config.get_text_column_names():
        tasks.append("convert_to_numbers")

    if config.should_train():
        training_tasks = [
            "train_model",
            "evaluate_model",
        ]
        if getattr(config, "should_calculate_feature_importance", lambda: False)() and not regression_suite:
            training_tasks.append("feature_importance")
        training_tasks.extend(["retrain_model", "display_mispredicted"])
        tasks.extend(training_tasks)

    if config.should_predict():
        predict_tasks = [
            "make_predictions"
        ]
        tasks.extend(predict_tasks)
        
    if not regression_suite:
        tasks.extend(["send_completetion_email"])

    return tasks
