"""Custom exception that shows where an error happened.

A normal Python error message does not always say which file and line caused
it. `CustomException` adds this information to the message.

Usage:
    try:
        ...
    except Exception as e:
        raise CustomException(e, sys)
"""

import sys 


def error_message_detail(error, error_detail:sys):
    """Build an error message with the file name and the line number.

    It must be called while an exception is being handled, because it reads
    the traceback of the current exception.

    Args:
        error: The original error (an exception or a text message).
        error_detail: The `sys` module, used to read the current traceback.

    Returns:
        A text like: "Error occured in Python script name [file.py]
        line number [12] error message[division by zero]".
    """
    _,_,exc_tb=error_detail.exc_info()
    file_name=exc_tb.tb_frame.f_code.co_filename
    error_message="Error occured in Python script name [{0}] line number [{1}] error message[{2}]".format(
        file_name, exc_tb.tb_lineno, str(error)
    )
    return error_message


class CustomException(Exception):
    """An exception whose message includes the file name and line number.

    Attributes:
        error_message: The full message with the file name, the line number
            and the text of the original error.
    """

    def __init__(self, error_message, error_detail:sys):
        """Create the exception and build the detailed message.

        Args:
            error_message: The original error (an exception or a text message).
            error_detail: The `sys` module. Always pass `sys`.
        """
        super().__init__(error_message)
        self.error_message=error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):
        """Return the detailed message, so it is shown when the error is printed."""
        return self.error_message
