#' Checks whether the variable specified in the by option is time-variant
#' The program allows only time-variant variables in the by option
#' @param df df
#' @param group group
#' @param by by
#' @note polars is suggested for better performance
#' @returns A logical value.
#' @noRd 
did_multiplegt_dyn_by_check <- function(
    df,
    group,
    by
) {
    df <- as.data.frame(df)
    n_values <- tapply(df[[by]], df[[group]], function(x) length(unique(x[!is.na(x)])))
    return(all(n_values <= 1, na.rm = TRUE))
}